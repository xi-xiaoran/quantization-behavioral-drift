#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
import argparse
from pathlib import Path

from cfv1_pipeline_common import (
    atomic_json,
    sha256_file,
    sha256_jsonable,
)


DROP_EXACT = {
    "calibration_token_pack_sha256",
    "calibration_sequences",
    "calibration_sequence_length_tokens",
    "exact_calibration_token_budget",
    "calibration_input_mode",
}


def cleanse(x):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            kl = str(k).lower()

            if kl.startswith("awq_"):
                continue

            if k in DROP_EXACT:
                continue

            if "calibration_token_pack" in kl:
                continue

            out[k] = cleanse(v)

        return out

    if isinstance(x, list):
        return [cleanse(v) for v in x]

    return copy.deepcopy(x)


def rtn_identity(base, runtime_sha):
    x = cleanse(base)

    x["quantizer"] = "rtn"
    x["weight_bits"] = 4
    x["activation_bits"] = 16
    x["group_size"] = 128

    x["calibration_source"] = "na"
    x["calibration_used"] = False

    x["rounding"] = "round_to_nearest"
    x["activation_aware_scaling"] = False
    x["hessian_used"] = False

    x["rtn_runtime_contract_sha256"] = runtime_sha

    return x


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--base-workspace", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--condition-registry", required=True)
    ap.add_argument("--runtime-contract", required=True)

    args = ap.parse_args()

    base = Path(args.base_workspace).resolve()
    ws = Path(args.workspace).resolve()
    cr_path = Path(args.condition_registry).resolve()
    runtime_path = Path(args.runtime_contract).resolve()

    template_path = (
        base /
        "awq_formal_workspace_v1" /
        "registry" /
        "phase1_mechanism_pipeline_registry_v1.json"
    )

    template = json.load(open(template_path))
    cr = json.load(open(cr_path))

    runtime_sha = sha256_file(runtime_path)

    ###########################################################################
    # Conditions
    ###########################################################################

    conditions = []

    for c0 in cr["conditions"]:
        mp = Path(c0["condition_manifest"]).resolve()
        cp = Path(c0["checkpoint_dir"]).resolve()

        if not mp.is_file():
            raise RuntimeError(f"missing condition manifest: {mp}")

        if not cp.is_dir():
            raise RuntimeError(f"missing checkpoint: {cp}")

        m = json.load(open(mp))

        checks = {
            "PASS": m.get("status") == "PASS",
            "completed": m.get("completed") is True,
            "quantizer": str(m.get("quantizer", "")).lower() == "rtn",
            "w4": int(m.get("weight_bits", -1)) == 4,
            "a16": int(m.get("activation_bits", -1)) == 16,
            "g128": int(m.get("group_size", -1)) == 128,
            "zero_point": m.get("zero_point") is True,
            "rounding": m.get("rounding") == "round_to_nearest",
            "no_calibration": m.get("calibration_used") is False,
            "no_awq_scaling": m.get("activation_aware_scaling") is False,
            "no_hessian": m.get("hessian_used") is False,
            "no_reuse": m.get("reused_quantized_checkpoint") is False,
            "formal": m.get("technical_smoke") is False,
            "scientific": m.get("scientific_output") is True,
            "reload_finite":
                m.get("reload_probe", {}).get("finite") is True,
        }

        bad = [k for k, v in checks.items() if not v]

        if bad:
            raise RuntimeError(
                f"condition failed formal audit {mp}: {bad}"
            )

        conditions.append({
            "condition_index": int(c0["condition_index"]),
            "condition_id": c0["condition_id"],

            "model_tag": c0["model_tag"],
            "model_revision": c0["model_revision"],

            "quantizer": "rtn",
            "weight_bits": 4,
            "activation_bits": 16,
            "group_size": 128,

            "zero_point": True,
            "rounding": "round_to_nearest",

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

    if len(conditions) != 5:
        raise RuntimeError(
            f"expected exactly 5 RTN conditions, got {len(conditions)}"
        )

    if len({x["model_tag"] for x in conditions}) != 5:
        raise RuntimeError("RTN must contain exactly one condition/model")

    ###########################################################################
    # Frozen models
    ###########################################################################

    models = []

    for c in conditions:
        tag = c["model_tag"]

        hits = [
            copy.deepcopy(m)
            for m in template["models"]
            if m["model_tag"] == tag
        ]

        if len(hits) != 1:
            raise RuntimeError(tag)

        models.append(hits[0])

    ###########################################################################
    # Collection targets: 5 FP + 5 RTN
    ###########################################################################

    collection_targets = []

    for m in models:
        tag = m["model_tag"]

        old = next(
            t for t in template["collection_targets"]
            if t["side"] == "fp"
            and t["model_tag"] == tag
        )

        ident = cleanse(old["semantic_identity"])

        ident.pop("rtn_runtime_contract_sha256", None)
        ident["rtn_runtime_contract_sha256"] = runtime_sha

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

        ident = rtn_identity(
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

    if len(collection_targets) != 10:
        raise RuntimeError("collection target count mismatch")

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
                and t.get("condition_id") is None
            )
        else:
            old = next(
                t for t in template["basis_targets"]
                if t["model_tag"] == tag
                and t.get("condition_id") is not None
            )

        ident = cleanse(old["semantic_identity"])
        ident["collection_semantic_hash"] = ct["semantic_hash"]
        ident["rtn_runtime_contract_sha256"] = runtime_sha

        if ct["side"] == "q":
            ident["quantizer"] = "rtn"
            ident["condition_id"] = ct["condition_id"]
            ident["calibration_source"] = "na"
            ident["calibration_used"] = False

        basis_targets.append({
            "target_id": ct["target_id"],
            "side": ct["side"],
            "model_tag": tag,
            "condition_id": ct.get("condition_id"),
            "resource_class": "basis",
            "semantic_identity": ident,
            "semantic_hash": sha256_jsonable(ident),
        })

    if len(basis_targets) != 10:
        raise RuntimeError("basis target count mismatch")

    ###########################################################################
    # Causal targets: 5 × 3 layers
    ###########################################################################

    causal_targets = []

    for c in conditions:
        tag = c["model_tag"]
        cid = c["condition_id"]

        model = next(
            x for x in models
            if x["model_tag"] == tag
        )

        fp_collect = next(
            x for x in collection_targets
            if x["target_id"] == f"fp__{tag}"
        )

        q_collect = next(
            x for x in collection_targets
            if x["target_id"] == f"q__{cid}"
        )

        fp_basis = next(
            x for x in basis_targets
            if x["target_id"] == f"fp__{tag}"
        )

        q_basis = next(
            x for x in basis_targets
            if x["target_id"] == f"q__{cid}"
        )

        if len(model["selected_layers"]) != 3:
            raise RuntimeError(
                f"{tag}: expected 3 selected layers"
            )

        for pos, layer in enumerate(model["selected_layers"]):
            old = next(
                t for t in template["causal_targets"]
                if t["model_tag"] == tag
                and int(t["layer"]) == int(layer)
            )

            ident = rtn_identity(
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

    if len(causal_targets) != 15:
        raise RuntimeError("causal target count mismatch")

    ###########################################################################
    # Formal registry
    ###########################################################################

    registry = {
        "status": "FROZEN",

        "registry_version":
            "phase1_rtn_w4_formal_v1",

        "workspace": str(ws),

        "technical_smoke": False,
        "scientific_output": True,

        "legacy_discovery_result_reuse": False,

        "protocol":
            copy.deepcopy(template["protocol"]),
        "protocol_sha256":
            template["protocol_sha256"],

        "scoring_contract":
            copy.deepcopy(template["scoring_contract"]),
        "scoring_contract_sha256":
            template["scoring_contract_sha256"],

        "evaluation_bundle_sha256":
            template["evaluation_bundle_sha256"],

        "rtn_runtime_contract":
            str(runtime_path),
        "rtn_runtime_contract_sha256":
            runtime_sha,

        "tasks":
            copy.deepcopy(template["tasks"]),

        "models":
            models,

        "conditions":
            conditions,

        "collection_targets":
            collection_targets,

        "basis_targets":
            basis_targets,

        "causal_targets":
            causal_targets,

        "counts": {
            "models": 5,
            "tasks": len(template["tasks"]),
            "conditions": 5,
            "collection_targets": 10,
            "basis_targets": 10,
            "causal_targets": 15,
        },
    }

    if registry["counts"]["tasks"] != 5:
        raise RuntimeError("expected 5 frozen tasks")

    out = (
        ws /
        "registry" /
        "phase1_mechanism_pipeline_registry_v1.json"
    )

    atomic_json(out, registry)

    print("RTN_FORMAL_REGISTRY_PASS=true")
    print("models=5")
    print("tasks=5")
    print("conditions=5")
    print("collection_targets=10")
    print("basis_targets=10")
    print("causal_targets=15")
    print("registry=", out)


if __name__ == "__main__":
    main()
