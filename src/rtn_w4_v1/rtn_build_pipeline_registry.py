#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from cfv1_pipeline_common import (
    atomic_json,
    sha256_file,
    sha256_jsonable,
)


def strip_awq_runtime(identity: dict, rtn_runtime_sha: str) -> dict:
    x = copy.deepcopy(identity)
    x.pop("awq_runtime_contract_sha256", None)
    x["rtn_runtime_contract_sha256"] = rtn_runtime_sha
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-workspace", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--condition-registry", required=True)
    ap.add_argument("--runtime-contract", required=True)
    ap.add_argument("--technical-smoke", action="store_true")
    args = ap.parse_args()

    base = Path(args.base_workspace).resolve()
    ws = Path(args.workspace).resolve()
    condition_registry_path = Path(
        args.condition_registry
    ).resolve()
    runtime_path = Path(args.runtime_contract).resolve()

    template_path = (
        base /
        "awq_formal_workspace_v1" /
        "registry" /
        "phase1_mechanism_pipeline_registry_v1.json"
    )

    template = json.load(open(template_path))
    cr = json.load(open(condition_registry_path))

    runtime_sha = sha256_file(runtime_path)

    ###########################################################################
    # Conditions
    ###########################################################################

    conditions = []

    for c0 in cr["conditions"]:
        mp = Path(c0["condition_manifest"]).resolve()
        cp = Path(c0["checkpoint_dir"]).resolve()

        if not mp.is_file():
            raise RuntimeError(f"condition manifest missing: {mp}")

        if not cp.is_dir():
            raise RuntimeError(f"checkpoint missing: {cp}")

        m = json.load(open(mp))

        if m["status"] != "PASS":
            raise RuntimeError(mp)

        if str(m["quantizer"]).lower() != "rtn":
            raise RuntimeError(mp)

        if m.get("calibration_used") is not False:
            raise RuntimeError(
                f"RTN unexpectedly used calibration: {mp}"
            )

        if m.get("reused_quantized_checkpoint") is not False:
            raise RuntimeError(mp)

        conditions.append({
            "condition_index": int(c0["condition_index"]),
            "condition_id": c0["condition_id"],
            "model_tag": c0["model_tag"],
            "model_revision": c0["model_revision"],

            "quantizer": "rtn",
            "weight_bits": 4,
            "activation_bits": 16,
            "group_size": 128,

            "calibration_source": "na",
            "calibration_used": False,

            "checkpoint_dir": str(cp),
            "checkpoint_config_sha256":
                m["checkpoint_config_sha256"],

            "condition_manifest": str(mp),
            "condition_manifest_sha256":
                sha256_file(mp),
        })

    conditions.sort(key=lambda x: x["condition_index"])

    model_tags = [c["model_tag"] for c in conditions]

    if len(set(model_tags)) != len(model_tags):
        raise RuntimeError("RTN must have exactly one condition per model")

    ###########################################################################
    # Models: exact same frozen model definitions/layers.
    ###########################################################################

    models = []

    for tag in model_tags:
        hits = [
            copy.deepcopy(m)
            for m in template["models"]
            if m["model_tag"] == tag
        ]

        if len(hits) != 1:
            raise RuntimeError(tag)

        models.append(hits[0])

    ###########################################################################
    # Collection targets
    ###########################################################################

    collection_targets = []

    for model in models:
        tag = model["model_tag"]

        old = next(
            t for t in template["collection_targets"]
            if t["side"] == "fp"
            and t["model_tag"] == tag
        )

        ident = strip_awq_runtime(
            old["semantic_identity"],
            runtime_sha,
        )

        tid = f"fp__{tag}"

        collection_targets.append({
            "target_id": tid,
            "side": "fp",
            "model_tag": tag,
            "resource_class": old["resource_class"],
            "semantic_identity": ident,
            "semantic_hash": sha256_jsonable(ident),
        })

    for c in conditions:
        tag = c["model_tag"]
        cid = c["condition_id"]

        old = next(
            t for t in template["collection_targets"]
            if t["side"] == "q"
            and t["model_tag"] == tag
        )

        ident = strip_awq_runtime(
            old["semantic_identity"],
            runtime_sha,
        )

        ident["condition_id"] = cid
        ident["condition_manifest_sha256"] = (
            c["condition_manifest_sha256"]
        )
        ident["checkpoint_config_sha256"] = (
            c["checkpoint_config_sha256"]
        )

        tid = f"q__{cid}"

        collection_targets.append({
            "target_id": tid,
            "side": "q",
            "model_tag": tag,
            "condition_id": cid,
            "resource_class": old["resource_class"],
            "semantic_identity": ident,
            "semantic_hash": sha256_jsonable(ident),
        })

    ###########################################################################
    # Basis targets
    ###########################################################################

    basis_targets = []

    for ct in collection_targets:
        tag = ct["model_tag"]

        if ct["side"] == "fp":
            old = next(
                t for t in template["basis_targets"]
                if t["model_tag"] == tag
                and t["condition_id"] is None
            )
        else:
            old = next(
                t for t in template["basis_targets"]
                if t["model_tag"] == tag
                and t["condition_id"] is not None
            )

        ident = copy.deepcopy(old["semantic_identity"])
        ident["collection_semantic_hash"] = ct["semantic_hash"]

        bt = {
            "target_id": ct["target_id"],
            "side": ct["side"],
            "model_tag": tag,
            "condition_id": ct.get("condition_id"),
            "resource_class": "basis",
            "semantic_identity": ident,
            "semantic_hash": sha256_jsonable(ident),
        }

        basis_targets.append(bt)

    ###########################################################################
    # Causal E3-E6 targets
    ###########################################################################

    causal_targets = []

    for c in conditions:
        tag = c["model_tag"]
        cid = c["condition_id"]

        model = next(
            m for m in models
            if m["model_tag"] == tag
        )

        fp_collect = next(
            t for t in collection_targets
            if t["target_id"] == f"fp__{tag}"
        )

        q_collect = next(
            t for t in collection_targets
            if t["target_id"] == f"q__{cid}"
        )

        fp_basis = next(
            t for t in basis_targets
            if t["target_id"] == f"fp__{tag}"
        )

        q_basis = next(
            t for t in basis_targets
            if t["target_id"] == f"q__{cid}"
        )

        for pos, layer in enumerate(model["selected_layers"]):
            old = next(
                t for t in template["causal_targets"]
                if t["model_tag"] == tag
                and int(t["layer"]) == int(layer)
            )

            ident = strip_awq_runtime(
                old["semantic_identity"],
                runtime_sha,
            )

            ident["condition_id"] = cid
            ident["condition_manifest_sha256"] = (
                c["condition_manifest_sha256"]
            )
            ident["layer"] = int(layer)
            ident["layer_position"] = int(pos)

            ident["fp_collection_hash"] = (
                fp_collect["semantic_hash"]
            )
            ident["q_collection_hash"] = (
                q_collect["semantic_hash"]
            )
            ident["fp_basis_hash"] = (
                fp_basis["semantic_hash"]
            )
            ident["q_basis_hash"] = (
                q_basis["semantic_hash"]
            )

            tid = f"{cid}__layer-{layer}"

            causal_targets.append({
                "target_id": tid,
                "condition_id": cid,
                "model_tag": tag,
                "layer": int(layer),
                "layer_position": int(pos),
                "resource_class": old["resource_class"],
                "semantic_identity": ident,
                "semantic_hash": sha256_jsonable(ident),
            })

    ###########################################################################
    # Registry
    ###########################################################################

    registry = {
        "status": "FROZEN",
        "registry_version":
            "phase1_rtn_w4_smoke_v1"
            if args.technical_smoke
            else "phase1_rtn_w4_formal_v1",

        "workspace": str(ws),

        "technical_smoke": bool(args.technical_smoke),
        "scientific_output": not bool(args.technical_smoke),
        "legacy_discovery_result_reuse": False,

        "protocol": template["protocol"],
        "protocol_sha256": template["protocol_sha256"],

        "scoring_contract":
            template["scoring_contract"],
        "scoring_contract_sha256":
            template["scoring_contract_sha256"],

        "evaluation_bundle_sha256":
            template["evaluation_bundle_sha256"],

        "rtn_runtime_contract": str(runtime_path),
        "rtn_runtime_contract_sha256": runtime_sha,

        "tasks": copy.deepcopy(template["tasks"]),
        "models": models,
        "conditions": conditions,

        "collection_targets": collection_targets,
        "basis_targets": basis_targets,
        "causal_targets": causal_targets,

        "counts": {
            "models": len(models),
            "tasks": len(template["tasks"]),
            "conditions": len(conditions),
            "collection_targets": len(collection_targets),
            "basis_targets": len(basis_targets),
            "causal_targets": len(causal_targets),
        },
    }

    expected_conditions = 1 if args.technical_smoke else 5

    if len(conditions) != expected_conditions:
        raise RuntimeError(
            f"condition count {len(conditions)} "
            f"!= {expected_conditions}"
        )

    if len(collection_targets) != 2 * expected_conditions:
        raise RuntimeError("collection count mismatch")

    if len(basis_targets) != 2 * expected_conditions:
        raise RuntimeError("basis count mismatch")

    if len(causal_targets) != 3 * expected_conditions:
        raise RuntimeError("causal count mismatch")

    out = (
        ws /
        "registry" /
        "phase1_mechanism_pipeline_registry_v1.json"
    )

    atomic_json(out, registry)

    print("RTN_PIPELINE_REGISTRY_PASS=true")
    print("technical_smoke=", args.technical_smoke)
    print("conditions=", len(conditions))
    print("collection_targets=", len(collection_targets))
    print("basis_targets=", len(basis_targets))
    print("causal_targets=", len(causal_targets))
    print("registry=", out)


if __name__ == "__main__":
    main()
