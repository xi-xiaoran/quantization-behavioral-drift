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
    RC, WS, FORMAL_ROOTS, formal_registry, get_quant_registry, get_model_entry,
    get_causal_target, load_quant_modules, load_json, read_jsonl, save_json,
    save_torch, sha256_file, projection, match_norm, gpu_name,
)

METHODS = [
    "quant_core_r16",
    "quant_core_r32",
    "local_readout_raw",
    "local_readout_normmatch_r16",
    "local_readout_normmatch_r32",
    "quant_core_r16_minus_local_readout",
    "quant_core_r16_minus_local_readout_normmatch",
    "quant_core_r32_minus_local_readout",
    "full_residual",
]

def make_patches(
    fps: torch.Tensor,
    qs: torch.Tensor,
    folds: list[int],
    jbasis: torch.Tensor,
    jranks: torch.Tensor,
    fp_bases: dict,
    layer: int,
):
    rows = []
    meta = []
    for i, fold in enumerate(folds):
        delta = (fps[i] - qs[i]).float()
        B = fp_bases["layers"][str(layer)][str(fold)]["basis"].float()
        if B.shape[1] < 32:
            raise RuntimeError(f"FP basis rank < 32: layer={layer} fold={fold} rank={B.shape[1]}")
        B16 = B[:, :16]
        B32 = B[:, :32]
        core16 = projection(delta, B16)
        core32 = projection(delta, B32)

        rj = int(jranks[i])
        J = jbasis[i, :rj].float().T.contiguous()
        readout = projection(delta, J)

        rnm16 = match_norm(readout, float(core16.norm()))
        rnm32 = match_norm(readout, float(core32.norm()))

        orth16 = core16 - projection(core16, J)
        orth32 = core32 - projection(core32, J)
        orth16_nm = match_norm(orth16, float(core16.norm()))

        vals = [
            core16,
            core32,
            readout,
            rnm16,
            rnm32,
            orth16,
            orth16_nm,
            orth32,
            delta,
        ]
        rows.append(torch.stack(vals, 0))
        cross16 = 0.0 if J.shape[1] == 0 else float((B16.T @ J).square().sum() / min(B16.shape[1], J.shape[1]))
        cross32 = 0.0 if J.shape[1] == 0 else float((B32.T @ J).square().sum() / min(B32.shape[1], J.shape[1]))
        meta.append({
            "delta_norm": float(delta.norm()),
            "core16_norm": float(core16.norm()),
            "core32_norm": float(core32.norm()),
            "readout_norm": float(readout.norm()),
            "orth16_norm": float(orth16.norm()),
            "orth32_norm": float(orth32.norm()),
            "readout_rank": rj,
            "overlap_core16_readout": cross16,
            "overlap_core32_readout": cross32,
        })
    return torch.stack(rows, 0), meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--row-batch", type=int, default=2)
    ap.add_argument("--method-batch", type=int, default=9)
    args = ap.parse_args()

    freg = formal_registry()
    cell = freg["condition_layer_cells"][args.cell_index]
    quantizer = cell["quantizer"]
    condition_id = cell["condition_id"]
    model_tag = cell["model_tag"]
    layer = int(cell["layer"])

    out = RC / "A_readout_geometry/results/raw" / quantizer / condition_id / f"layer_{layer}"
    manifest_path = out / "manifest.json"
    if manifest_path.is_file() and load_json(manifest_path).get("status") == "PASS":
        print("A_CAUSAL_REUSE_PASS=true", condition_id, layer)
        return

    reg = get_quant_registry(quantizer)
    causal, pipe = load_quant_modules(quantizer)
    target = get_causal_target(reg, condition_id, layer)
    fp, q, tok, model_entry, _ = causal.load_models(reg, target)
    label_ids = causal.validate_label_ids(tok, model_entry)
    pad_id = int(tok.pad_token_id)
    scoring = load_json(WS / "protocol/evaluation_scoring_v1.json")

    formal_root = FORMAL_ROOTS[quantizer]
    fp_collect = formal_root / "collection" / f"fp__{model_tag}"
    q_collect = formal_root / "collection" / f"q__{condition_id}"
    fp_basis_dir = formal_root / "basis" / f"fp__{model_tag}"
    fp_bases = torch.load(fp_basis_dir / "bases.pt", map_location="cpu", weights_only=False)

    jac_root = RC / "A_readout_geometry/intermediate/jacobian_cache" / model_tag
    if load_json(jac_root / "manifest.json").get("status") != "PASS":
        raise RuntimeError(f"A Jacobian cache not PASS: {model_tag}")

    task_manifests = {}
    try:
        with torch.inference_mode():
            for task_entry in reg["tasks"]:
                task = task_entry["task"]
                all_rows = read_jsonl(Path(task_entry["data_path"]))
                fh = torch.load(fp_collect / task / "hidden.pt", map_location="cpu", weights_only=False)
                qh = torch.load(q_collect / task / "hidden.pt", map_location="cpu", weights_only=False)
                fbeh = read_jsonl(fp_collect / task / "behavior.jsonl")
                qbeh = read_jsonl(q_collect / task / "behavior.jsonl")
                jac = torch.load(jac_root / task / "jacobian.pt", map_location="cpu", weights_only=False)

                if fh["row_ids"] != qh["row_ids"] or fh["row_ids"] != jac["row_ids"]:
                    raise RuntimeError(f"row alignment mismatch: {task}")
                if [int(x) for x in fh["fold_ids"]] != [int(x) for x in qh["fold_ids"]]:
                    raise RuntimeError(f"fold alignment mismatch: {task}")

                rowmap = {r["id"]: r for r in all_rows}
                rows = [rowmap[rid] for rid in fh["row_ids"]]
                token_lists = [
                    tok(pipe.build_prompt(r, scoring), add_special_tokens=False).input_ids
                    for r in rows
                ]
                option_counts = [len(r["options"]) for r in rows]
                fp_pred = np.asarray([int(x["pred_idx"]) for x in fbeh], dtype=np.int16)
                q_pred = np.asarray([int(x["pred_idx"]) for x in qbeh], dtype=np.int16)
                folds = [int(x) for x in fh["fold_ids"]]
                fps = fh["states"][layer].float()
                qs = qh["states"][layer].float()
                jb = jac["basis"][layer]
                jr_obj = jac["local_ranks"]

                if isinstance(jr_obj, dict):
                    jr = (
                        jr_obj[layer]
                        if layer in jr_obj
                        else jr_obj[str(layer)]
                    )
                else:
                    # Backward-compatible reader for any legacy cache.
                    jr = jr_obj

                n = len(rows)
                qout = torch.full((n, len(METHODS)), -1, dtype=torch.int16)
                fout = torch.full_like(qout, -1)
                patch_meta = [None] * n

                rb = max(1, args.row_batch)
                for st in range(0, n, rb):
                    en = min(n, st + rb)
                    patches, meta = make_patches(
                        fps[st:en], qs[st:en], folds[st:en],
                        jb[st:en], jr[st:en], fp_bases, layer,
                    )
                    pq, _ = causal.run_patch_grid(
                        q,
                        token_lists[st:en],
                        option_counts[st:en],
                        label_ids,
                        layer,
                        patches,
                        METHODS,
                        pad_id,
                        args.method_batch,
                    )
                    pf, _ = causal.run_patch_grid(
                        fp,
                        token_lists[st:en],
                        option_counts[st:en],
                        label_ids,
                        layer,
                        -patches,
                        METHODS,
                        pad_id,
                        args.method_batch,
                    )
                    qout[st:en] = pq
                    fout[st:en] = pf
                    patch_meta[st:en] = meta
                    if st % max(1000, rb) == 0 or en == n:
                        print(json.dumps({
                            "event": "A_causal",
                            "condition": condition_id,
                            "layer": layer,
                            "task": task,
                            "completed": en,
                            "total": n,
                        }), flush=True)

                payload = {
                    "format": "reviewer_controls_A_causal_v1",
                    "quantizer": quantizer,
                    "condition_id": condition_id,
                    "model_tag": model_tag,
                    "layer": layer,
                    "task": task,
                    "row_ids": fh["row_ids"],
                    "fold_ids": folds,
                    "fp_pred": torch.from_numpy(fp_pred),
                    "q_pred": torch.from_numpy(q_pred),
                    "method_names": METHODS,
                    "q_patched_pred": qout,
                    "fp_patched_pred": fout,
                    "patch_meta": patch_meta,
                }
                p = out / task / "causal.pt"
                save_torch(p, payload)
                task_manifests[task] = {
                    "rows": n,
                    "natural_flips": int((fp_pred != q_pred).sum()),
                    "path": str(p),
                    "sha256": sha256_file(p),
                }
                del payload, qout, fout
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        del q, fp
        gc.collect()
        torch.cuda.empty_cache()

    manifest = {
        "status": "PASS",
        "artifact_type": "A_readout_geometry_formal_causal",
        "quantizer": quantizer,
        "condition_id": condition_id,
        "model_tag": model_tag,
        "layer": layer,
        "methods": METHODS,
        "tasks": task_manifests,
        "gpu": gpu_name(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    save_json(manifest_path, manifest)
    print("A_CAUSAL_FORMAL_PASS=true", condition_id, layer)

if __name__ == "__main__":
    main()
