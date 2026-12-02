#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os

import torch

from rc_common import (
    RC, formal_registry, load_json, save_json, save_torch,
    sha256_file, SEED, gpu_name,
)

MAX_RANK = 48

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-index", type=int, required=True)
    args = ap.parse_args()

    freg = formal_registry()
    model = freg["models"][args.model_index]
    model_tag = model["model_tag"]
    layers = [int(x) for x in model["selected_layers"]]

    outroot = RC / "C_full_vocab/bases/native" / model_tag
    manifest_path = outroot / "manifest.json"
    if manifest_path.is_file() and load_json(manifest_path).get("status") == "PASS":
        print("C_NATIVE_BASIS_REUSE_PASS=true", model_tag)
        return

    cp = RC / "C_full_vocab/collection" / f"fp__{model_tag}" / "collection.pt"
    cm = load_json(RC / "C_full_vocab/collection" / f"fp__{model_tag}" / "manifest.json")
    if cm.get("status") != "PASS":
        raise RuntimeError(f"C FP collection not PASS: {model_tag}")
    coll = torch.load(cp, map_location="cpu", weights_only=False)
    folds = torch.tensor(coll["fold_ids"], dtype=torch.long)
    device = torch.device("cuda:0")

    payload = {
        "format": "reviewer_controls_C_native_crossfit_pca_v1",
        "model_tag": model_tag,
        "layers": {},
        "max_rank": MAX_RANK,
        "crossfit_folds": 5,
        "seed": SEED,
    }
    rank_manifest = {}
    for layer in layers:
        X = coll["states"][layer].float()
        payload["layers"][str(layer)] = {}
        rank_manifest[str(layer)] = {}
        for fold in range(5):
            x = X[folds != fold].contiguous()
            c = x - x.mean(0)
            pooled = c.to(device=device, dtype=torch.float32)
            torch.manual_seed(SEED + layer * 100 + fold)
            torch.cuda.manual_seed_all(SEED + layer * 100 + fold)
            _u, s, vh = torch.linalg.svd(pooled, full_matrices=False)
            r = min(MAX_RANK, int(vh.shape[0]))
            B = vh[:r].T.detach().cpu().float().contiguous()
            var = s.square()
            frac48 = float(var[:r].sum() / var.sum().clamp_min(1e-12))
            payload["layers"][str(layer)][str(fold)] = {
                "basis": B,
                "rank": r,
                "captured_variance_top48": frac48,
                "fit_rows": int(x.shape[0]),
            }
            rank_manifest[str(layer)][str(fold)] = {
                "rank": r,
                "captured_variance_top48": frac48,
            }
            del pooled, s, vh, B
            gc.collect()
            torch.cuda.empty_cache()
            print(json.dumps({
                "event": "C_native_basis",
                "model": model_tag,
                "layer": layer,
                "fold": fold,
                "rank": r,
                "captured_variance_top48": frac48,
            }), flush=True)

    p = outroot / "bases.pt"
    save_torch(p, payload)
    manifest = {
        "status": "PASS",
        "artifact_type": "C_full_vocab_native_crossfit_basis",
        "model_tag": model_tag,
        "layers": rank_manifest,
        "bases_path": str(p),
        "bases_sha256": sha256_file(p),
        "gpu": gpu_name(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    save_json(manifest_path, manifest)
    print("C_NATIVE_BASIS_FORMAL_PASS=true", model_tag)

if __name__ == "__main__":
    main()
