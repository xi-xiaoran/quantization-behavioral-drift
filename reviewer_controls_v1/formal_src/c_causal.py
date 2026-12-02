#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch

from rc_common import (
    RC, FORMAL_ROOTS, formal_registry, get_quant_registry, get_causal_target,
    load_quant_modules, load_json, read_jsonl, save_json, save_torch,
    sha256_file, projection, match_norm, random_rotation, pad_batch, gpu_name,
)

RANKS = [1,2,4,8,16,32,48]
RAND_RANKS = [8,16,32]
RAND_SEEDS = [101,211,307]

def run_full_vocab_patch_grid(model, pipe, token_lists, layer, patches, pad_id, method_batch=8):
    # patches [B,M,d], CPU/float32 is fine.
    B, M, _ = patches.shape
    device = torch.device("cuda:0")
    base_ids, base_mask, base_pos = pad_batch(token_lists, pad_id, device)
    pred = torch.empty((B, M), dtype=torch.int32)
    block = pipe.get_transformer_layers(model)[layer]

    for j in range(0, M, method_batch):
        en = min(M, j + method_batch)
        mb = en - j
        ids = base_ids[:, None, :].expand(B, mb, base_ids.shape[1]).reshape(B * mb, -1).contiguous()
        mask = base_mask[:, None, :].expand(B, mb, base_mask.shape[1]).reshape(B * mb, -1).contiguous()
        pos = base_pos[:, None].expand(B, mb).reshape(-1).contiguous()
        p = patches[:, j:en, :].reshape(B * mb, -1)
        ar = torch.arange(B * mb, device=device)

        def hook(module, hook_args):
            x = hook_args[0].clone()
            x[ar, pos] = x[ar, pos] + p.to(device=x.device, dtype=x.dtype)
            return (x,) + tuple(hook_args[1:])

        h = block.register_forward_pre_hook(hook)
        try:
            out = model(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )
            pr = torch.argmax(out.logits[ar, pos], dim=-1).reshape(B, mb)
            pred[:, j:en] = pr.detach().cpu().to(torch.int32)
        finally:
            h.remove()
        del ids, mask, pos, p, out
        torch.cuda.empty_cache()
    return pred

def build_flip_methods(delta, fold, B1, B2, layer):
    vals = []
    names = []
    rotations = {}
    for prefix, B in [("C1", B1), ("C2", B2)]:
        K = int(B.shape[1])
        for r in RANKS:
            if r <= K:
                vals.append(projection(delta, B[:, :r]))
                names.append(f"{prefix}_prefix_r{r}")
        for r in RAND_RANKS:
            if r <= K:
                core = projection(delta, B[:, :r])
                cn = float(core.norm())
                for seed in RAND_SEEDS:
                    key = (prefix, K, r, seed)
                    if key not in rotations:
                        R = random_rotation(K, 4242000 + layer * 10000 + int(fold) * 100 + int(seed))
                        rotations[key] = B @ R[:, :r]
                    vals.append(match_norm(projection(delta, rotations[key]), cn))
                    names.append(f"{prefix}_rand{seed}_r{r}")
    vals.append(delta)
    names.append("full_residual")
    return names, torch.stack(vals, 0)

def build_stable_methods(delta, B1, B2):
    names = ["C1_prefix_r16", "C2_prefix_r16", "full_residual"]
    vals = [
        projection(delta, B1[:, :16]),
        projection(delta, B2[:, :16]),
        delta,
    ]
    return names, torch.stack(vals, 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--row-batch", type=int, default=2)
    ap.add_argument("--method-batch", type=int, default=8)
    args = ap.parse_args()

    freg = formal_registry()
    cell = freg["condition_layer_cells"][args.cell_index]
    quantizer = cell["quantizer"]
    condition_id = cell["condition_id"]
    model_tag = cell["model_tag"]
    layer = int(cell["layer"])

    outroot = RC / "C_full_vocab/causal" / quantizer / condition_id / f"layer_{layer}"
    manifest_path = outroot / "manifest.json"
    if manifest_path.is_file() and load_json(manifest_path).get("status") == "PASS":
        print("C_CAUSAL_REUSE_PASS=true", condition_id, layer)
        return

    fp_coll_path = RC / "C_full_vocab/collection" / f"fp__{model_tag}" / "collection.pt"
    q_coll_path = RC / "C_full_vocab/collection" / f"q__{condition_id}" / "collection.pt"
    if load_json(fp_coll_path.parent / "manifest.json").get("status") != "PASS":
        raise RuntimeError("C FP collection not PASS")
    if load_json(q_coll_path.parent / "manifest.json").get("status") != "PASS":
        raise RuntimeError("C Q collection not PASS")
    fcoll = torch.load(fp_coll_path, map_location="cpu", weights_only=False)
    qcoll = torch.load(q_coll_path, map_location="cpu", weights_only=False)
    if fcoll["row_ids"] != qcoll["row_ids"] or fcoll["fold_ids"] != qcoll["fold_ids"]:
        raise RuntimeError("C collection row/fold mismatch")

    native_path = RC / "C_full_vocab/bases/native" / model_tag / "bases.pt"
    if load_json(native_path.parent / "manifest.json").get("status") != "PASS":
        raise RuntimeError("C native basis not PASS")
    native = torch.load(native_path, map_location="cpu", weights_only=False)

    transferred_path = FORMAL_ROOTS["gptq"] / "basis" / f"fp__{model_tag}" / "bases.pt"
    transferred = torch.load(transferred_path, map_location="cpu", weights_only=False)

    rows = read_jsonl(RC / "C_full_vocab/dataset/frozen_eval_rows.jsonl")
    if [r["id"] for r in rows] != fcoll["row_ids"]:
        raise RuntimeError("C dataset row identity mismatch")

    fp_pred = fcoll["top1_token"].numpy()
    q_pred = qcoll["top1_token"].numpy()
    flips = fp_pred != q_pred
    flip_idx = np.nonzero(flips)[0].astype(np.int64)
    stable_idx = np.nonzero(~flips)[0].astype(np.int64)

    reg = get_quant_registry(quantizer)
    causal, pipe = load_quant_modules(quantizer)
    target = get_causal_target(reg, condition_id, layer)
    fp, q, tok, model_entry, _ = causal.load_models(reg, target)
    pad_id = int(tok.pad_token_id)

    fps = fcoll["states"][layer].float()
    qs = qcoll["states"][layer].float()
    folds = [int(x) for x in fcoll["fold_ids"]]

    flip_names = None
    q_flip = None
    f_flip = None
    stable_names = ["C1_prefix_r16", "C2_prefix_r16", "full_residual"]
    q_stable = torch.full((len(stable_idx), len(stable_names)), -1, dtype=torch.int32)
    f_stable = torch.full_like(q_stable, -1)

    try:
        with torch.inference_mode():
            if len(flip_idx):
                # Names are fixed because both C1 and C2 have rank >= 48 by construction.
                sample_fold = folds[int(flip_idx[0])]
                B1 = transferred["layers"][str(layer)][str(sample_fold)]["basis"].float()
                B2 = native["layers"][str(layer)][str(sample_fold)]["basis"].float()
                flip_names, _ = build_flip_methods(
                    fps[int(flip_idx[0])] - qs[int(flip_idx[0])],
                    sample_fold, B1, B2, layer
                )
                q_flip = torch.full((len(flip_idx), len(flip_names)), -1, dtype=torch.int32)
                f_flip = torch.full_like(q_flip, -1)

                rb = max(1, args.row_batch)
                for st in range(0, len(flip_idx), rb):
                    en = min(len(flip_idx), st + rb)
                    idxs = flip_idx[st:en]
                    patches_rows = []
                    for idx in idxs:
                        fold = folds[int(idx)]
                        B1 = transferred["layers"][str(layer)][str(fold)]["basis"].float()
                        B2 = native["layers"][str(layer)][str(fold)]["basis"].float()
                        names, p = build_flip_methods(
                            fps[int(idx)] - qs[int(idx)], fold, B1, B2, layer
                        )
                        if names != flip_names:
                            raise RuntimeError("C flip method identity drift")
                        patches_rows.append(p)
                    patches = torch.stack(patches_rows, 0)
                    toks = [
                        tok(rows[int(i)]["context"], add_special_tokens=False).input_ids
                        for i in idxs
                    ]
                    q_flip[st:en] = run_full_vocab_patch_grid(
                        q, pipe, toks, layer, patches, pad_id, args.method_batch
                    )
                    f_flip[st:en] = run_full_vocab_patch_grid(
                        fp, pipe, toks, layer, -patches, pad_id, args.method_batch
                    )
                    if st % max(128, rb) == 0 or en == len(flip_idx):
                        print(json.dumps({
                            "event": "C_causal_flips",
                            "condition": condition_id,
                            "layer": layer,
                            "completed": en,
                            "total": len(flip_idx),
                        }), flush=True)

            # Stable-row harm only for the two primary rank-16 bases and full residual.
            rb = max(1, args.row_batch)
            for st in range(0, len(stable_idx), rb):
                en = min(len(stable_idx), st + rb)
                idxs = stable_idx[st:en]
                patches_rows = []
                for idx in idxs:
                    fold = folds[int(idx)]
                    B1 = transferred["layers"][str(layer)][str(fold)]["basis"].float()
                    B2 = native["layers"][str(layer)][str(fold)]["basis"].float()
                    names, p = build_stable_methods(
                        fps[int(idx)] - qs[int(idx)], B1, B2
                    )
                    if names != stable_names:
                        raise RuntimeError("C stable method identity drift")
                    patches_rows.append(p)
                patches = torch.stack(patches_rows, 0)
                toks = [
                    tok(rows[int(i)]["context"], add_special_tokens=False).input_ids
                    for i in idxs
                ]
                q_stable[st:en] = run_full_vocab_patch_grid(
                    q, pipe, toks, layer, patches, pad_id, args.method_batch
                )
                f_stable[st:en] = run_full_vocab_patch_grid(
                    fp, pipe, toks, layer, -patches, pad_id, args.method_batch
                )
                if st % max(512, rb) == 0 or en == len(stable_idx):
                    print(json.dumps({
                        "event": "C_causal_stable",
                        "condition": condition_id,
                        "layer": layer,
                        "completed": en,
                        "total": len(stable_idx),
                    }), flush=True)
    finally:
        del q, fp
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "format": "reviewer_controls_C_full_vocab_causal_v1",
        "quantizer": quantizer,
        "condition_id": condition_id,
        "model_tag": model_tag,
        "layer": layer,
        "row_ids": fcoll["row_ids"],
        "fold_ids": folds,
        "fp_top1_token": fcoll["top1_token"],
        "q_top1_token": qcoll["top1_token"],
        "flip_row_indices": torch.from_numpy(flip_idx),
        "stable_row_indices": torch.from_numpy(stable_idx),
        "flip_method_names": flip_names or [],
        "q_flip_patched_top1": q_flip if q_flip is not None else torch.empty((0,0), dtype=torch.int32),
        "fp_flip_patched_top1": f_flip if f_flip is not None else torch.empty((0,0), dtype=torch.int32),
        "stable_method_names": stable_names,
        "q_stable_patched_top1": q_stable,
        "fp_stable_patched_top1": f_stable,
        "basis_C1": "transferred frozen Phase-1 FP task-shared cross-fit basis",
        "basis_C2": "LAMBADA-native FP 5-fold cross-fit PCA top-48",
    }
    p = outroot / "causal.pt"
    save_torch(p, payload)
    manifest = {
        "status": "PASS",
        "artifact_type": "C_full_vocab_formal_causal",
        "quantizer": quantizer,
        "condition_id": condition_id,
        "model_tag": model_tag,
        "layer": layer,
        "rows": len(rows),
        "natural_flips": int(len(flip_idx)),
        "stable_rows": int(len(stable_idx)),
        "flip_methods": len(payload["flip_method_names"]),
        "stable_methods": len(stable_names),
        "causal_path": str(p),
        "causal_sha256": sha256_file(p),
        "gpu": gpu_name(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    save_json(manifest_path, manifest)
    print("C_CAUSAL_FORMAL_PASS=true", condition_id, layer)

if __name__ == "__main__":
    main()
