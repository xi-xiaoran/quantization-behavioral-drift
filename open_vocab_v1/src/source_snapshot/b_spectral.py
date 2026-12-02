#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path

import torch

from rc_common import (
    RC, TASKS, SEED, formal_registry, load_json, save_json, save_torch,
    sha256_file, projector_overlap, config_id, gpu_name,
)

KMAXS = [48, 96, 128, None]
RHOS = [0.90, 0.95, 0.99]
TAUS = [0.05, 0.10, 0.20]

def materialize(B99, cumulative, task_vv, rho, tau_k, kmax):
    k = int(torch.searchsorted(
        cumulative,
        torch.tensor(rho, dtype=cumulative.dtype)
    ).item()) + 1
    B = B99[:, :k].float()
    rels = []
    for task in TASKS:
        vv = task_vv[task][:k].float()
        rels.append(vv / vv.sum().clamp_min(1e-12))
    rel = torch.stack(rels, 0)
    tau = float(tau_k / k)
    support = (rel >= tau).sum(0) >= 5
    idx = torch.nonzero(support, as_tuple=False).flatten()
    precap = int(idx.numel())
    cap_hit = False
    if kmax is not None and idx.numel() > kmax:
        cap_hit = True
        score = rel[:, idx].amin(0)
        idx = idx[torch.argsort(score, descending=True)[:kmax]]
        idx = idx.sort().values
    return {
        "candidate_pca_k": int(k),
        "precap_shared_k": precap,
        "actual_shared_rank": int(idx.numel()),
        "cap_hit": bool(cap_hit),
        "tau": tau,
        "indices": idx.to(torch.int32),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-index", type=int, required=True)
    args = ap.parse_args()

    freg = formal_registry()
    target = freg["B_spectral_targets"][args.target_index]
    target_id = target["target_id"]
    model_tag = target["model_tag"]
    layers = [int(x) for x in target["selected_layers"]]
    collect = Path(target["collection_root"])
    old_basis_root = Path(target["basis_root"])

    outroot = RC / "B_basis_sensitivity/bases/spectral_cache" / target_id
    manifest_path = outroot / "manifest.json"
    if manifest_path.is_file() and load_json(manifest_path).get("status") == "PASS":
        print("B_SPECTRAL_REUSE_PASS=true", target_id)
        return

    device = torch.device("cuda:0")
    task_payload = {}
    for task in TASKS:
        task_payload[task] = torch.load(
            collect / task / "hidden.pt",
            map_location="cpu",
            weights_only=False,
        )

    old = torch.load(old_basis_root / "bases.pt", map_location="cpu", weights_only=False)
    layer_manifest = {}

    for layer in layers:
        layer_manifest[str(layer)] = {}
        for fold in range(5):
            centered = {}
            scaled = []
            for task in TASKS:
                h = task_payload[task]
                states = h["states"][layer].float()
                folds = torch.tensor(h["fold_ids"], dtype=torch.long)
                x = states[folds != fold].contiguous()
                c = x - x.mean(0)
                centered[task] = c
                scaled.append(c / math.sqrt(float(c.shape[0])))

            pooled = torch.cat(scaled, 0).to(device=device, dtype=torch.float32)
            torch.manual_seed(SEED + layer * 100 + fold)
            torch.cuda.manual_seed_all(SEED + layer * 100 + fold)
            _u, s, vh = torch.linalg.svd(pooled, full_matrices=False)
            var = s.square()
            cumulative = (torch.cumsum(var, 0) / var.sum().clamp_min(1e-12))
            k99 = int(torch.searchsorted(
                cumulative,
                torch.tensor(0.99, device=device, dtype=cumulative.dtype)
            ).item()) + 1
            B99 = vh[:k99].T.detach().cpu().float().contiguous()
            cumulative_cpu = cumulative[:k99].detach().cpu().float().contiguous()
            task_vv = {}
            for task in TASKS:
                z = centered[task].to(device=device, dtype=torch.float32) @ B99.to(device)
                task_vv[task] = z.var(0, unbiased=False).detach().cpu().float().contiguous()

            configs = {}
            for kmax in KMAXS:
                for rho in RHOS:
                    for tau in TAUS:
                        cid = config_id(kmax, rho, tau)
                        fit = materialize(B99, cumulative_cpu, task_vv, rho, tau, kmax)
                        configs[cid] = {
                            "max_shared_dim": "uncapped" if kmax is None else int(kmax),
                            "rho": float(rho),
                            "tau_k": float(tau),
                            "candidate_pca_k": fit["candidate_pca_k"],
                            "precap_shared_k": fit["precap_shared_k"],
                            "actual_shared_rank": fit["actual_shared_rank"],
                            "cap_hit": fit["cap_hit"],
                            "tau": fit["tau"],
                            "indices": fit["indices"],
                        }

            baseline = configs["kmax-048__rho-095__tauk-010"]
            Bnew = B99[:, baseline["indices"].long()].float()
            Bold = old["layers"][str(layer)][str(fold)]["basis"].float()
            overlap = projector_overlap(Bold, Bnew)
            if Bold.shape != Bnew.shape or overlap < 0.999:
                raise RuntimeError(
                    f"baseline reproduction failed target={target_id} layer={layer} fold={fold} "
                    f"old={tuple(Bold.shape)} new={tuple(Bnew.shape)} overlap={overlap}"
                )

            payload = {
                "format": "reviewer_controls_B_spectral_cache_v1",
                "target_id": target_id,
                "model_tag": model_tag,
                "side": target["side"],
                "quantizer": target["quantizer"],
                "condition_id": target["condition_id"],
                "layer": layer,
                "fold": fold,
                "B99": B99,
                "cumulative_variance_to_k99": cumulative_cpu,
                "task_direction_variance": task_vv,
                "k99": k99,
                "configs": configs,
                "baseline_old_new_overlap": overlap,
            }
            p = outroot / f"layer_{layer}" / f"fold_{fold}.pt"
            save_torch(p, payload)
            layer_manifest[str(layer)][str(fold)] = {
                "path": str(p),
                "sha256": sha256_file(p),
                "k99": k99,
                "baseline_old_new_overlap": overlap,
                "config_ranks": {
                    cid: int(meta["actual_shared_rank"])
                    for cid, meta in configs.items()
                },
                "cap_hit": {
                    cid: bool(meta["cap_hit"])
                    for cid, meta in configs.items()
                },
            }
            print(json.dumps({
                "event": "B_spectral",
                "target": target_id,
                "layer": layer,
                "fold": fold,
                "k99": k99,
                "baseline_overlap": overlap,
            }), flush=True)
            del pooled, s, vh, var, cumulative, B99, task_vv, payload
            gc.collect()
            torch.cuda.empty_cache()

    manifest = {
        "status": "PASS",
        "artifact_type": "B_spectral_cache",
        "target_id": target_id,
        "model_tag": model_tag,
        "side": target["side"],
        "quantizer": target["quantizer"],
        "condition_id": target["condition_id"],
        "layers": layer_manifest,
        "cartesian_configs": 36,
        "gpu": gpu_name(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    save_json(manifest_path, manifest)
    print("B_SPECTRAL_FORMAL_PASS=true", target_id)

if __name__ == "__main__":
    main()
