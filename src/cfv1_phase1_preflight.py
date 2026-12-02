#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from cfv1_pipeline_common import (
    TASKS,
    atomic_json,
    load_json,
    sha256_file,
    sha256_jsonable,
    stable_depth_layer,
)


def idempotent_json(path: Path, obj: Any) -> None:
    if path.exists():
        old = load_json(path)
        if old != obj:
            raise RuntimeError(f"Refusing to overwrite non-identical frozen artifact: {path}")
        return
    atomic_json(path, obj)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--bundle-protocol", required=True)
    ap.add_argument("--resource-profile", required=True)
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    src_contract = Path(args.bundle_protocol).resolve()
    src_resource = Path(args.resource_profile).resolve()

    # Stage-2A is the only accepted Q source for this Phase-1 mechanism pipeline.
    s2a_log = ws / "manifests" / "stage2a_audit.log"
    s2a_marker = "CONFIRMATORY_V1_STAGE2A_AUDIT_PASS=true"
    if not s2a_log.is_file() or s2a_marker not in s2a_log.read_text(encoding="utf-8"):
        raise RuntimeError("Stage2A final audit is not frozen PASS")

    frozen = load_json(ws / "protocol" / "frozen_protocol.json")
    scoring = load_json(ws / "protocol" / "evaluation_scoring_v1.json")
    model_reg = load_json(ws / "protocol" / "model_registry.json")
    task_reg = load_json(ws / "protocol" / "task_registry.json")
    eval_freeze = load_json(ws / "data" / "evaluation" / "EVALUATION_FREEZE.json")
    cond_reg = load_json(ws / "registry" / "phase_a_condition_registry.json")
    s2a_catalog = load_json(ws / "registry" / "artifact_catalog_stage2a.json")
    contract = load_json(src_contract)
    resource = load_json(src_resource)

    if frozen["status"] != "FROZEN_BEFORE_CONFIRMATORY_RESULTS":
        raise RuntimeError("base frozen protocol invalid")
    if scoring["status"] != "FROZEN_BEFORE_CONFIRMATORY_MODEL_RESULTS":
        raise RuntimeError("scoring protocol invalid")
    if contract["status"] != "FROZEN_BEFORE_PHASE1_MECHANISM_RESULTS_AFTER_ENGINEERING_SMOKE_AMENDMENT":
        raise RuntimeError(f"mechanism contract invalid: {contract.get('status')}")
    if tuple(contract["tasks"]) != TASKS:
        raise RuntimeError("mechanism task order mismatch")
    if int(contract["shared_basis"]["m_shared"]) != 5:
        raise RuntimeError("m_shared must be 5")
    if int(contract["shared_basis"]["max_shared_dim"]) != 48:
        raise RuntimeError("max_shared_dim must be 48")
    if cond_reg["status"] != "FROZEN" or int(cond_reg["n_conditions"]) != 10:
        raise RuntimeError("Phase-A condition registry invalid")
    if s2a_catalog["status"] != "FROZEN" or int(s2a_catalog["n_quantized_checkpoints"]) != 10:
        raise RuntimeError("Stage2A artifact catalog invalid")
    if int(eval_freeze["total_rows"]) != 24869:
        raise RuntimeError("evaluation freeze row count changed")

    model_by_tag = {x["tag"]: x for x in model_reg["models"]}
    task_tags = tuple(x["tag"] for x in task_reg["tasks"])
    if task_tags != TASKS:
        raise RuntimeError(f"task registry order changed: {task_tags}")

    protocol_dst = ws / "protocol" / "phase1_mechanism_contract_v1.json"
    resource_dst = ws / "protocol" / "resource_profile_shared_v1.json"
    idempotent_json(protocol_dst, contract)
    idempotent_json(resource_dst, resource)

    model_entries = []
    depth_fracs = [float(x) for x in contract["layers"]["normalized_depth_fractions"]]
    for tag, spec in model_by_tag.items():
        # Resolve exact local snapshot and revision from frozen Stage2A registry, not from HF/network.
        matches = [c for c in cond_reg["conditions"] if c["model_tag"] == tag]
        if len(matches) != 2:
            raise RuntimeError(f"{tag}: expected two calibration conditions")
        c0 = matches[0]
        fp_snapshot = Path(c0["fp_snapshot"]).resolve()
        cfg = load_json(fp_snapshot / "config.json")
        n_layers = int(cfg["num_hidden_layers"])
        layers = [stable_depth_layer(n_layers, f) for f in depth_fracs]
        if len(set(layers)) != len(layers):
            raise RuntimeError(f"{tag}: normalized-depth mapping collapsed layers: {layers}")
        label_manifest = ws / "protocol" / "model_choice_labels" / f"{tag}.json"
        if not label_manifest.is_file():
            raise FileNotFoundError(label_manifest)
        lm = load_json(label_manifest)
        if lm["revision"] != c0["model_revision"]:
            raise RuntimeError(f"{tag}: label-token revision mismatch")
        model_entries.append({
            "model_tag": tag,
            "family": spec["family"],
            "nominal_params_b": spec["nominal_params_b"],
            "hf_id": c0["hf_id"],
            "model_revision": c0["model_revision"],
            "fp_snapshot": str(fp_snapshot),
            "fp_config_sha256": sha256_file(fp_snapshot / "config.json"),
            "num_hidden_layers": n_layers,
            "selected_layers": layers,
            "selected_depth_fractions": [float(layer / max(1, n_layers - 1)) for layer in layers],
            "choice_label_manifest": str(label_manifest),
            "choice_label_manifest_sha256": sha256_file(label_manifest),
        })

    eval_entries = []
    for task in TASKS:
        d = ws / "data" / "evaluation" / task
        data = d / "data.jsonl"
        manifest = d / "manifest.json"
        if not data.is_file() or not manifest.is_file():
            raise FileNotFoundError(d)
        m = load_json(manifest)
        if sha256_file(data) != m["sha256"]:
            raise RuntimeError(f"{task}: frozen evaluation data changed")
        eval_entries.append({
            "task": task,
            "n_rows": int(m["n_rows"]),
            "data_path": str(data),
            "data_sha256": m["sha256"],
            "manifest_path": str(manifest),
            "manifest_sha256": sha256_file(manifest),
        })

    # Normalize condition records and verify catalog/manifests remain frozen.
    catalog_by_id = {x["condition_id"]: x for x in s2a_catalog["artifacts"]}
    conditions = []
    for c in cond_reg["conditions"]:
        cid = c["condition_id"]
        if cid not in catalog_by_id:
            raise RuntimeError(f"Missing Stage2A catalog record: {cid}")
        ca = catalog_by_id[cid]
        manifest = Path(c["condition_manifest"]).resolve()
        checkpoint = Path(c["checkpoint_dir"]).resolve()
        if not manifest.is_file() or not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(f"{cid}: missing checkpoint artifacts")
        conditions.append({
            "condition_id": cid,
            "condition_index": int(c["array_index"]),
            "model_tag": c["model_tag"],
            "model_revision": c["model_revision"],
            "quantizer": c["quantizer"],
            "weight_bits": int(c["weight_bits"]),
            "activation_bits": int(c["activation_bits"]),
            "group_size": int(c["group_size"]),
            "calibration_source": c["calibration_source"],
            "checkpoint_dir": str(checkpoint),
            "condition_manifest": str(manifest),
            "condition_manifest_sha256": sha256_file(manifest),
            "checkpoint_config_sha256": sha256_file(checkpoint / "config.json"),
            "calibration_token_pack_sha256": c["calibration_token_pack_sha256"],
        })

    eval_hash_bundle = sha256_jsonable([(x["task"], x["data_sha256"]) for x in eval_entries])
    # Dependency-local semantic identities are intentional: changing a later causal
    # protocol, scheduler, or adding a new quantizer must not invalidate reusable FP
    # collection. Only inputs that can change the artifact's scientific meaning enter
    # that artifact's semantic hash.
    base_semantic = {
        "collection_semantics": contract["implementation_semantics"]["collection"],
        "scoring_contract_sha256": sha256_file(ws / "protocol" / "evaluation_scoring_v1.json"),
        "evaluation_bundle_sha256": eval_hash_bundle,
        "layer_protocol": contract["layers"],
    }

    collection_targets = []
    for m in model_entries:
        identity = {
            **base_semantic,
            "side": "fp",
            "model_tag": m["model_tag"],
            "model_revision": m["model_revision"],
            "fp_config_sha256": m["fp_config_sha256"],
            "layers": m["selected_layers"],
        }
        collection_targets.append({
            "target_id": f"fp__{m['model_tag']}",
            "side": "fp",
            "model_tag": m["model_tag"],
            "resource_class": "large" if float(m["nominal_params_b"]) >= float(resource["large_model_threshold_b"]) else "small",
            "semantic_identity": identity,
            "semantic_hash": sha256_jsonable(identity),
        })
    for c in conditions:
        m = next(x for x in model_entries if x["model_tag"] == c["model_tag"])
        identity = {
            **base_semantic,
            "side": "q",
            "condition_id": c["condition_id"],
            "condition_manifest_sha256": c["condition_manifest_sha256"],
            "checkpoint_config_sha256": c["checkpoint_config_sha256"],
            "layers": m["selected_layers"],
        }
        collection_targets.append({
            "target_id": f"q__{c['condition_id']}",
            "side": "q",
            "condition_id": c["condition_id"],
            "model_tag": c["model_tag"],
            "resource_class": "large" if float(m["nominal_params_b"]) >= float(resource["large_model_threshold_b"]) else "small",
            "semantic_identity": identity,
            "semantic_hash": sha256_jsonable(identity),
        })

    basis_targets = []
    for t in collection_targets:
        identity = {
            "basis_semantics": contract["implementation_semantics"]["basis"],
            "collection_semantic_hash": t["semantic_hash"],
            "basis_estimator": contract["shared_basis"],
            "crossfit": contract["crossfit"],
        }
        basis_targets.append({
            "target_id": t["target_id"],
            "side": t["side"],
            "model_tag": t["model_tag"],
            "condition_id": t.get("condition_id"),
            "resource_class": "basis",
            "semantic_identity": identity,
            "semantic_hash": sha256_jsonable(identity),
        })

    causal_targets = []
    for c in conditions:
        m = next(x for x in model_entries if x["model_tag"] == c["model_tag"])
        for pos, layer in enumerate(m["selected_layers"]):
            identity = {
                "causal_semantics": contract["implementation_semantics"]["causal"],
                "condition_id": c["condition_id"],
                "condition_manifest_sha256": c["condition_manifest_sha256"],
                "layer": int(layer),
                "layer_position": pos,
                "fp_collection_hash": next(x["semantic_hash"] for x in collection_targets if x["target_id"] == f"fp__{c['model_tag']}"),
                "q_collection_hash": next(x["semantic_hash"] for x in collection_targets if x["target_id"] == f"q__{c['condition_id']}"),
                "fp_basis_hash": next(x["semantic_hash"] for x in basis_targets if x["target_id"] == f"fp__{c['model_tag']}"),
                "q_basis_hash": next(x["semantic_hash"] for x in basis_targets if x["target_id"] == f"q__{c['condition_id']}"),
                "E3_E4": contract["E3_E4"],
                "E5": contract["E5"],
                "E6": contract["E6"],
            }
            causal_targets.append({
                "target_id": f"{c['condition_id']}__layer-{layer}",
                "condition_id": c["condition_id"],
                "model_tag": c["model_tag"],
                "layer": int(layer),
                "layer_position": pos,
                "resource_class": "large" if float(m["nominal_params_b"]) >= float(resource["large_model_threshold_b"]) else "small",
                "semantic_identity": identity,
                "semantic_hash": sha256_jsonable(identity),
            })

    registry = {
        "status": "FROZEN",
        "registry_version": "phase1_mechanism_pipeline_v1_1",
        "workspace": str(ws),
        "protocol": str(protocol_dst),
        "protocol_sha256": sha256_file(protocol_dst),
        "resource_profile": str(resource_dst),
        "resource_profile_sha256": sha256_file(resource_dst),
        "scoring_contract": str(ws / "protocol" / "evaluation_scoring_v1.json"),
        "scoring_contract_sha256": base_semantic["scoring_contract_sha256"],
        "stage2a_registry": str(ws / "registry" / "phase_a_condition_registry.json"),
        "stage2a_registry_sha256": sha256_file(ws / "registry" / "phase_a_condition_registry.json"),
        "stage2a_catalog": str(ws / "registry" / "artifact_catalog_stage2a.json"),
        "stage2a_catalog_sha256": sha256_file(ws / "registry" / "artifact_catalog_stage2a.json"),
        "evaluation_bundle_sha256": eval_hash_bundle,
        "models": model_entries,
        "tasks": eval_entries,
        "conditions": conditions,
        "collection_targets": collection_targets,
        "basis_targets": basis_targets,
        "causal_targets": causal_targets,
        "counts": {
            "models": len(model_entries),
            "tasks": len(eval_entries),
            "conditions": len(conditions),
            "collection_targets": len(collection_targets),
            "basis_targets": len(basis_targets),
            "causal_targets": len(causal_targets),
        },
    }
    if registry["counts"] != {"models": 5, "tasks": 5, "conditions": 10, "collection_targets": 15, "basis_targets": 15, "causal_targets": 30}:
        raise RuntimeError(f"unexpected pipeline counts {registry['counts']}")

    reg_path = ws / "registry" / "phase1_mechanism_pipeline_registry_v1.json"
    idempotent_json(reg_path, registry)
    preflight = {
        "status": "PASS",
        "scientific_results_seen": False,
        "stage2a_frozen": True,
        "m_shared": 5,
        "max_shared_dim": 48,
        "if_fewer_than_48": "no_padding",
        "n_models": 5,
        "n_tasks": 5,
        "n_conditions": 10,
        "n_collection_targets": 15,
        "n_basis_targets": 15,
        "n_causal_targets": 30,
        "registry": str(reg_path),
        "registry_sha256": sha256_file(reg_path),
        "protocol_sha256": sha256_file(protocol_dst),
    }
    idempotent_json(ws / "manifests" / "phase1_mechanism_preflight_v1.json", preflight)

    print("PHASE1_MECHANISM_PREFLIGHT_V1_1_PASS=true")
    print("models=5 tasks=5 conditions=10 collection_targets=15 basis_targets=15 causal_targets=30")
    print("m_shared=5 max_shared_dim=48 no_padding=true")
    for m in model_entries:
        print(m["model_tag"], "layers=", m["selected_layers"], "actual_depths=", [round(x, 6) for x in m["selected_depth_fractions"]])


if __name__ == "__main__":
    main()
