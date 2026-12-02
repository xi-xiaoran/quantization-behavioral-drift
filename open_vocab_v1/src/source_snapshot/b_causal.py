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
    RC, WS, FORMAL_ROOTS, formal_registry, get_quant_registry, get_causal_target,
    load_quant_modules, load_json, read_jsonl, save_json, save_torch, sha256_file,
    projection, match_norm, random_rotation, gpu_name,
)

RANK_GRID = [1,2,4,8,16,32,48,64,96,128,256]
RAND_RANKS = [8,16,32]
NEC_RANKS = [16,32]
RAND_SEEDS = [101,211,307]

# Current B causal design:
# hold the original Phase1 basis parameters fixed and remove only
# the artificial Kmax=48 cap.  The Kmax=48 causal baseline is
# reused from the already-completed Phase1 E5/E6 results.
TARGET_CONFIG_ID = "kmax-uncapped__rho-095__tauk-010"

def load_fold_cache(model_tag: str, layer: int):
    root = RC / "B_basis_sensitivity/bases/spectral_cache" / f"fp__{model_tag}"
    if load_json(root / "manifest.json").get("status") != "PASS":
        raise RuntimeError(f"FP spectral cache not PASS: {model_tag}")
    return [
        torch.load(
            root / f"layer_{layer}" / f"fold_{f}.pt",
            map_location="cpu",
            weights_only=False,
        )
        for f in range(5)
    ]

def config_plan(fold_cache, cid: str):
    ks = [int(x["configs"][cid]["actual_shared_rank"]) for x in fold_cache]
    min_k = min(ks)
    prefixes = [r for r in RANK_GRID if r <= min_k]
    rand = [r for r in RAND_RANKS if r <= min_k]
    nec = [r for r in NEC_RANKS if r <= min_k]
    return {
        "rank_by_fold": ks,
        "min_rank": min_k,
        "prefix_ranks": prefixes,
        "random_ranks": rand,
        "necessity_ranks": nec,
    }

def build_method_names(plan):
    names = []
    for r in plan["prefix_ranks"]:
        names.append(f"prefix_r{r}")
    for r in plan["random_ranks"]:
        for seed in RAND_SEEDS:
            names.append(f"rand{seed}_r{r}")
    names.append("full_shared")
    for r in plan["necessity_ranks"]:
        names.append(f"remainder_r{r}")
        for seed in RAND_SEEDS:
            names.append(f"randrem{seed}_r{r}")
    names.append("full_residual")
    return names

def build_patches(
    fps, qs, folds, fold_cache, cid, plan, method_names, layer
):
    rows = []
    rotations = {}
    for i, fold in enumerate(folds):
        delta = (fps[i] - qs[i]).float()
        fc = fold_cache[int(fold)]
        meta = fc["configs"][cid]
        idx = meta["indices"].long()
        B = fc["B99"][:, idx].float()
        K = int(B.shape[1])
        vals = []
        for r in plan["prefix_ranks"]:
            vals.append(projection(delta, B[:, :r]))
        for r in plan["random_ranks"]:
            for seed in RAND_SEEDS:
                key = (int(fold), K, r, seed)
                if key not in rotations:
                    R = random_rotation(K, 4242000 + layer * 10000 + int(fold) * 100 + int(seed))
                    rotations[key] = B @ R[:, :r]
                core = projection(delta, B[:, :r])
                cn = float(core.norm())
                vals.append(match_norm(projection(delta, rotations[key]), cn))
        vals.append(projection(delta, B))
        for r in plan["necessity_ranks"]:
            core = projection(delta, B[:, :r])
            cn = float(core.norm())
            vals.append(delta - core)
            for seed in RAND_SEEDS:
                key = (int(fold), K, r, seed)
                if key not in rotations:
                    R = random_rotation(K, 4242000 + layer * 10000 + int(fold) * 100 + int(seed))
                    rotations[key] = B @ R[:, :r]
                removed = match_norm(projection(delta, rotations[key]), cn)
                vals.append(delta - removed)
        vals.append(delta)
        if len(vals) != len(method_names):
            raise RuntimeError(f"method count mismatch {len(vals)} != {len(method_names)}")
        rows.append(torch.stack(vals, 0))
    return torch.stack(rows, 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--row-batch", type=int, default=2)
    ap.add_argument("--method-batch", type=int, default=12)
    args = ap.parse_args()

    freg = formal_registry()
    cell = freg["condition_layer_cells"][args.cell_index]
    quantizer = cell["quantizer"]
    condition_id = cell["condition_id"]
    model_tag = cell["model_tag"]
    layer = int(cell["layer"])

    out = RC / "B_basis_sensitivity/causal" / quantizer / condition_id / f"layer_{layer}"
    manifest_path = out / "manifest.json"
    if manifest_path.is_file() and load_json(manifest_path).get("status") == "PASS":
        print("B_CAUSAL_REUSE_PASS=true", condition_id, layer)
        return

    fold_cache = load_fold_cache(model_tag, layer)
    config_ids = [TARGET_CONFIG_ID]

    if any(
        TARGET_CONFIG_ID not in x["configs"]
        for x in fold_cache
    ):
        raise RuntimeError(
            f"missing targeted B config: {TARGET_CONFIG_ID}"
        )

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

    task_manifest = {}
    try:
        with torch.inference_mode():
            for task_entry in reg["tasks"]:
                task = task_entry["task"]
                rows_all = read_jsonl(Path(task_entry["data_path"]))
                fh = torch.load(fp_collect / task / "hidden.pt", map_location="cpu", weights_only=False)
                qh = torch.load(q_collect / task / "hidden.pt", map_location="cpu", weights_only=False)
                fbeh = read_jsonl(fp_collect / task / "behavior.jsonl")
                qbeh = read_jsonl(q_collect / task / "behavior.jsonl")
                if fh["row_ids"] != qh["row_ids"]:
                    raise RuntimeError(f"row mismatch {task}")
                rowmap = {r["id"]: r for r in rows_all}
                rows = [rowmap[rid] for rid in fh["row_ids"]]
                fp_pred = np.asarray([int(x["pred_idx"]) for x in fbeh], dtype=np.int16)
                q_pred = np.asarray([int(x["pred_idx"]) for x in qbeh], dtype=np.int16)
                flip_idx = np.nonzero(fp_pred != q_pred)[0].astype(np.int64)
                folds_all = [int(x) for x in fh["fold_ids"]]
                fps = fh["states"][layer].float()
                qs = qh["states"][layer].float()

                token_lists_all = [
                    tok(pipe.build_prompt(r, scoring), add_special_tokens=False).input_ids
                    for r in rows
                ]
                option_counts_all = [len(r["options"]) for r in rows]

                config_payloads = {}
                if len(flip_idx):
                    flip_token_lists = [token_lists_all[i] for i in flip_idx]
                    flip_options = [option_counts_all[i] for i in flip_idx]
                    flip_folds = [folds_all[i] for i in flip_idx]
                    flip_fps = fps[flip_idx]
                    flip_qs = qs[flip_idx]

                    for ci, cid in enumerate(config_ids):
                        plan = config_plan(fold_cache, cid)
                        names = build_method_names(plan)
                        qout = torch.full((len(flip_idx), len(names)), -1, dtype=torch.int16)
                        fout = torch.full_like(qout, -1)
                        rb = max(1, args.row_batch)
                        for st in range(0, len(flip_idx), rb):
                            en = min(len(flip_idx), st + rb)
                            patches = build_patches(
                                flip_fps[st:en], flip_qs[st:en], flip_folds[st:en],
                                fold_cache, cid, plan, names, layer,
                            )
                            pq, _ = causal.run_patch_grid(
                                q,
                                flip_token_lists[st:en],
                                flip_options[st:en],
                                label_ids,
                                layer,
                                patches,
                                names,
                                pad_id,
                                args.method_batch,
                            )
                            pf, _ = causal.run_patch_grid(
                                fp,
                                flip_token_lists[st:en],
                                flip_options[st:en],
                                label_ids,
                                layer,
                                -patches,
                                names,
                                pad_id,
                                args.method_batch,
                            )
                            qout[st:en] = pq
                            fout[st:en] = pf
                        config_payloads[cid] = {
                            "plan": plan,
                            "method_names": names,
                            "q_patched_pred": qout,
                            "fp_patched_pred": fout,
                        }
                        print(json.dumps({
                            "event": "B_causal_config",
                            "condition": condition_id,
                            "layer": layer,
                            "task": task,
                            "config_index": ci + 1,
                            "configs_total": len(config_ids),
                            "config_id": cid,
                            "flips": len(flip_idx),
                        }), flush=True)
                        gc.collect()
                        torch.cuda.empty_cache()

                payload = {
                    "format": "reviewer_controls_B_causal_v1",
                    "quantizer": quantizer,
                    "condition_id": condition_id,
                    "model_tag": model_tag,
                    "layer": layer,
                    "task": task,
                    "row_ids": fh["row_ids"],
                    "fold_ids": folds_all,
                    "fp_pred": torch.from_numpy(fp_pred),
                    "q_pred": torch.from_numpy(q_pred),
                    "flip_row_indices": torch.from_numpy(flip_idx),
                    "configs": config_payloads,
                }
                p = out / task / "causal.pt"
                save_torch(p, payload)
                task_manifest[task] = {
                    "rows": len(rows),
                    "natural_flips": int(len(flip_idx)),
                    "configs": len(config_payloads),
                    "path": str(p),
                    "sha256": sha256_file(p),
                }
                del payload, config_payloads
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        del q, fp
        gc.collect()
        torch.cuda.empty_cache()

    manifest = {
        "status": "PASS",
        "artifact_type": "B_basis_sensitivity_formal_causal",
        "quantizer": quantizer,
        "condition_id": condition_id,
        "model_tag": model_tag,
        "layer": layer,
        "cartesian_configs": 1,
        "targeted_config_id": TARGET_CONFIG_ID,
        "baseline_kmax48_reused_from_phase1": True,
        "tasks": task_manifest,
        "gpu": gpu_name(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    save_json(manifest_path, manifest)
    print("B_CAUSAL_FORMAL_PASS=true", condition_id, layer)

if __name__ == "__main__":
    main()
