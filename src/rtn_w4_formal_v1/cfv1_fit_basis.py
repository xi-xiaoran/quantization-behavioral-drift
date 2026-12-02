#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch

from cfv1_pipeline_common import (
    TASKS, atomic_json, atomic_torch_save, fit_shared_balanced, load_json, sha256_file,
)


def source_sha() -> str:
    return sha256_file(Path(__file__).resolve())


def load_target(reg: dict[str, Any], target_id: str | None, target_map: str | None, target_index: int | None) -> dict[str, Any]:
    if target_id is not None:
        hits = [x for x in reg["basis_targets"] if x["target_id"] == target_id]
        if len(hits) != 1:
            raise RuntimeError(target_id)
        return hits[0]
    mapping = load_json(Path(target_map))
    return load_target(reg, mapping["targets"][int(target_index)], None, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--target-id")
    ap.add_argument("--target-map")
    ap.add_argument("--target-index", type=int)
    ap.add_argument("--input-root")
    ap.add_argument("--output-root")
    ap.add_argument("--technical-smoke", action="store_true")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    reg = load_json(ws / "registry" / "phase1_mechanism_pipeline_registry_v1.json")
    contract = load_json(ws / "protocol" / "phase1_mechanism_contract_v1.json")
    target = load_target(reg, args.target_id, args.target_map, args.target_index)
    root = Path(args.input_root).resolve() if args.input_root else ws / "outputs" / "phase1_mechanism_v1"
    outroot = Path(args.output_root).resolve() if args.output_root else ws / "outputs" / "phase1_mechanism_v1"
    collect = root / "collection" / target["target_id"]
    cm = load_json(collect / "manifest.json")
    if cm["status"] != "PASS":
        raise RuntimeError("collection not PASS")
    expected_collect_hash = target["semantic_identity"]["collection_semantic_hash"]
    if cm["semantic_hash"] != expected_collect_hash:
        raise RuntimeError("collection semantic mismatch")
    if bool(cm.get("technical_smoke")) != bool(args.technical_smoke):
        raise RuntimeError("smoke/full collection mismatch")

    out = outroot / "basis" / target["target_id"]
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        old = load_json(manifest_path)
        if old.get("status") == "PASS" and old.get("semantic_hash") == target["semantic_hash"] and bool(old.get("technical_smoke")) == bool(args.technical_smoke):
            print("BASIS_REUSE_PASS=true", target["target_id"])
            return
        raise RuntimeError(f"Existing non-reusable basis artifact: {manifest_path}")

    if not torch.cuda.is_available():
        raise RuntimeError("basis fit requires CUDA for frozen exact-GPU-SVD protocol")
    device = torch.device("cuda:0")
    m = next(x for x in reg["models"] if x["model_tag"] == target["model_tag"])
    layers = [int(x) for x in m["selected_layers"]]
    task_hidden = {}
    for task in TASKS:
        payload = torch.load(collect / task / "hidden.pt", map_location="cpu", weights_only=False)
        task_hidden[task] = payload

    basis_payload: dict[str, Any] = {
        "format": "cfv1_crossfit_task_shared_basis_v1",
        "target_id": target["target_id"],
        "side": target["side"],
        "model_tag": target["model_tag"],
        "condition_id": target.get("condition_id"),
        "layers": {},
    }
    rank_summary = {}
    p = contract["shared_basis"]
    for layer in layers:
        basis_payload["layers"][str(layer)] = {}
        rank_summary[str(layer)] = {}
        for fold in range(int(contract["crossfit"]["n_folds"])):
            mats = {}
            counts = {}
            for task in TASKS:
                h = task_hidden[task]
                states = h["states"][layer].float()
                folds = torch.tensor(h["fold_ids"], dtype=torch.long)
                keep = folds != fold
                mats[task] = states[keep].contiguous()
                counts[task] = int(keep.sum())
            fit = fit_shared_balanced(
                mats, rho=float(p["rho"]), tau_k=float(p["tau_k"]), m_shared=int(p["m_shared"]),
                max_shared_dim=int(p["max_shared_dim"]), seed=int(contract["crossfit"]["seed"]) + layer * 100 + fold,
                device=device,
            )
            fit["fit_row_counts"] = counts
            basis_payload["layers"][str(layer)][str(fold)] = fit
            rank_summary[str(layer)][str(fold)] = int(fit["shared_k"])
            del mats, fit
            torch.cuda.empty_cache()

    atomic_torch_save(out / "bases.pt", basis_payload)
    manifest = {
        "status": "PASS", "artifact_type": "basis", "target_id": target["target_id"],
        "side": target["side"], "model_tag": target["model_tag"], "condition_id": target.get("condition_id"),
        "semantic_hash": target["semantic_hash"], "semantic_identity": target["semantic_identity"],
        "technical_smoke": bool(args.technical_smoke),
        "collection_manifest": str(collect / "manifest.json"),
        "collection_manifest_sha256": sha256_file(collect / "manifest.json"),
        "bases_path": str(out / "bases.pt"), "bases_sha256": sha256_file(out / "bases.pt"),
        "shared_rank_by_layer_fold": rank_summary,
        "m_shared": 5, "max_shared_dim": 48, "no_padding": True,
        "source_code_sha256": source_sha(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(0),
    }
    atomic_json(manifest_path, manifest)
    print("BASIS_PASS=true", target["target_id"], "shared_ranks=", rank_summary)


if __name__ == "__main__":
    main()
