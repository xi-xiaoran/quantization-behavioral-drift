#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

from cfv1_pipeline_common import sha256_file, sha256_jsonable


def main():
    ws = Path(sys.argv[1]).resolve()
    awf = Path(sys.argv[2]).resolve()

    old = json.load(open(
        ws / "registry" / "phase1_mechanism_pipeline_registry_v1.json"
    ))

    cr = json.load(open(
        awf / "registry" / "phase_awq_w4_formal_condition_registry_v1.json"
    ))

    runtime_path = awf / "runtime" / "awq_w4_runtime_contract_v1.json"
    runtime_sha = sha256_file(runtime_path)

    conditions = []

    for c in cr["conditions"]:
        manifest = Path(c["condition_manifest"]).resolve()
        checkpoint = Path(c["checkpoint_dir"]).resolve()

        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(checkpoint / "config.json")

        m = json.load(open(manifest))

        if m.get("status") != "PASS":
            raise RuntimeError(f"checkpoint manifest not PASS: {manifest}")

        if m.get("condition_id") != c["condition_id"]:
            raise RuntimeError("condition manifest identity mismatch")

        if m.get("legacy_result_reuse") is not False:
            raise RuntimeError("legacy result reuse detected")

        if m.get("reused_quantized_checkpoint") is not False:
            raise RuntimeError("reused quantized checkpoint detected")

        conditions.append({
            "condition_id": c["condition_id"],
            "condition_index": int(c["array_index"]),
            "model_tag": c["model_tag"],
            "model_revision": c["model_revision"],
            "quantizer": "awq",
            "weight_bits": 4,
            "activation_bits": 16,
            "group_size": 128,
            "calibration_source": c["calibration_source"],
            "calibration_token_pack_sha256":
                c["calibration_token_pack_sha256"],
            "checkpoint_dir": str(checkpoint),
            "condition_manifest": str(manifest),
            "condition_manifest_sha256": sha256_file(manifest),
            "checkpoint_config_sha256":
                sha256_file(checkpoint / "config.json"),
        })

    assert len(conditions) == 10

    models = copy.deepcopy(old["models"])
    tasks = copy.deepcopy(old["tasks"])

    base = {
        "collection_semantics":
            old["collection_targets"][0]["semantic_identity"][
                "collection_semantics"
            ],
        "scoring_contract_sha256":
            old["scoring_contract_sha256"],
        "evaluation_bundle_sha256":
            old["evaluation_bundle_sha256"],
        "layer_protocol":
            old["collection_targets"][0]["semantic_identity"][
                "layer_protocol"
            ],

        # Ensures GPTQ-runtime FP artifacts can never collide/reuse.
        "awq_runtime_contract_sha256": runtime_sha,
    }

    collection_targets = []

    # Fresh AWQ-runtime FP collection for each model.
    for m in models:
        ident = {
            **base,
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
            "resource_class":
                "large"
                if m["model_tag"] in {
                    "qwen25_14b_instruct",
                    "mistral_nemo_instruct_2407",
                }
                else "small",
            "semantic_identity": ident,
            "semantic_hash": sha256_jsonable(ident),
        })

    # AWQ Q collections.
    for c in conditions:
        m = next(
            x for x in models
            if x["model_tag"] == c["model_tag"]
        )

        ident = {
            **base,
            "side": "q",
            "condition_id": c["condition_id"],
            "condition_manifest_sha256":
                c["condition_manifest_sha256"],
            "checkpoint_config_sha256":
                c["checkpoint_config_sha256"],
            "layers": m["selected_layers"],
        }

        collection_targets.append({
            "target_id": f"q__{c['condition_id']}",
            "side": "q",
            "condition_id": c["condition_id"],
            "model_tag": c["model_tag"],
            "resource_class":
                "large"
                if c["model_tag"] in {
                    "qwen25_14b_instruct",
                    "mistral_nemo_instruct_2407",
                }
                else "small",
            "semantic_identity": ident,
            "semantic_hash": sha256_jsonable(ident),
        })

    assert len(collection_targets) == 15

    # Exact frozen basis estimator/crossfit protocol reused.
    old_basis_identity = old["basis_targets"][0]["semantic_identity"]

    basis_targets = []

    for t in collection_targets:
        ident = {
            "basis_semantics":
                old_basis_identity["basis_semantics"],
            "collection_semantic_hash":
                t["semantic_hash"],
            "basis_estimator":
                copy.deepcopy(old_basis_identity["basis_estimator"]),
            "crossfit":
                copy.deepcopy(old_basis_identity["crossfit"]),
        }

        basis_targets.append({
            "target_id": t["target_id"],
            "side": t["side"],
            "model_tag": t["model_tag"],
            "condition_id": t.get("condition_id"),
            "resource_class": "basis",
            "semantic_identity": ident,
            "semantic_hash": sha256_jsonable(ident),
        })

    assert len(basis_targets) == 15

    causal_targets = []

    # Reuse frozen E3/E4/E5/E6 protocol objects verbatim.
    old_ct = old["causal_targets"][0]["semantic_identity"]

    for c in conditions:
        m = next(
            x for x in models
            if x["model_tag"] == c["model_tag"]
        )

        fp_tid = f"fp__{c['model_tag']}"
        q_tid = f"q__{c['condition_id']}"

        fp_ch = next(
            x["semantic_hash"]
            for x in collection_targets
            if x["target_id"] == fp_tid
        )
        q_ch = next(
            x["semantic_hash"]
            for x in collection_targets
            if x["target_id"] == q_tid
        )
        fp_bh = next(
            x["semantic_hash"]
            for x in basis_targets
            if x["target_id"] == fp_tid
        )
        q_bh = next(
            x["semantic_hash"]
            for x in basis_targets
            if x["target_id"] == q_tid
        )

        for pos, layer in enumerate(m["selected_layers"]):
            ident = {
                "causal_semantics":
                    old_ct["causal_semantics"],
                "condition_id":
                    c["condition_id"],
                "condition_manifest_sha256":
                    c["condition_manifest_sha256"],
                "layer": int(layer),
                "layer_position": int(pos),
                "fp_collection_hash": fp_ch,
                "q_collection_hash": q_ch,
                "fp_basis_hash": fp_bh,
                "q_basis_hash": q_bh,
                "E3_E4": copy.deepcopy(old_ct["E3_E4"]),
                "E5": copy.deepcopy(old_ct["E5"]),
                "E6": copy.deepcopy(old_ct["E6"]),
                "awq_runtime_contract_sha256": runtime_sha,
            }

            causal_targets.append({
                "target_id":
                    f"{c['condition_id']}__layer-{layer}",
                "condition_id": c["condition_id"],
                "model_tag": c["model_tag"],
                "layer": int(layer),
                "layer_position": int(pos),
                "resource_class":
                    "large"
                    if c["model_tag"] in {
                        "qwen25_14b_instruct",
                        "mistral_nemo_instruct_2407",
                    }
                    else "small",
                "semantic_identity": ident,
                "semantic_hash": sha256_jsonable(ident),
            })

    assert len(causal_targets) == 30

    reg = {
        "status": "FROZEN",
        "registry_version": "phase1_awq_w4_formal_v1",

        "workspace": str(awf),

        "protocol":
            str(ws / "protocol" /
                "phase1_mechanism_contract_v1.json"),
        "protocol_sha256":
            sha256_file(
                ws / "protocol" /
                "phase1_mechanism_contract_v1.json"
            ),

        "scoring_contract":
            str(ws / "protocol" /
                "evaluation_scoring_v1.json"),
        "scoring_contract_sha256":
            old["scoring_contract_sha256"],

        "evaluation_bundle_sha256":
            old["evaluation_bundle_sha256"],

        "awq_runtime_contract": str(runtime_path),
        "awq_runtime_contract_sha256": runtime_sha,

        "models": models,
        "tasks": tasks,
        "conditions": conditions,

        "collection_targets": collection_targets,
        "basis_targets": basis_targets,
        "causal_targets": causal_targets,

        "counts": {
            "models": 5,
            "tasks": 5,
            "conditions": 10,
            "collection_targets": 15,
            "basis_targets": 15,
            "causal_targets": 30,
        },

        "legacy_discovery_result_reuse": False,
        "technical_smoke": False,
        "scientific_output": True,
    }

    dst = (
        awf / "registry" /
        "phase1_mechanism_pipeline_registry_v1.json"
    )

    dst.write_text(
        json.dumps(reg, indent=2, sort_keys=True) + "\n"
    )

    maps = awf / "registry" / "maps"
    maps.mkdir(parents=True, exist_ok=True)

    def write_map(name, targets):
        p = maps / name
        p.write_text(json.dumps({
            "targets": targets,
            "n": len(targets),
        }, indent=2) + "\n")

    coll_large = [
        t["target_id"]
        for t in collection_targets
        if t["resource_class"] == "large"
    ]

    coll_small = [
        t["target_id"]
        for t in collection_targets
        if t["resource_class"] == "small"
    ]

    # Exactly 6 large, 9 small.
    assert len(coll_large) == 6
    assert len(coll_small) == 9

    write_map("collection_h200.json", coll_large)
    write_map("collection_a100_01.json", coll_small[::2])
    write_map("collection_a100_02.json", coll_small[1::2])

    write_map(
        "basis.json",
        [t["target_id"] for t in basis_targets]
    )

    causal_large = [
        t["target_id"]
        for t in causal_targets
        if t["resource_class"] == "large"
    ]
    causal_small = [
        t["target_id"]
        for t in causal_targets
        if t["resource_class"] == "small"
    ]

    assert len(causal_large) == 12
    assert len(causal_small) == 18

    write_map("causal_h200.json", causal_large)
    write_map("causal_a100_01.json", causal_small[::2])
    write_map("causal_a100_02.json", causal_small[1::2])

    assert len(causal_small[::2]) == 9
    assert len(causal_small[1::2]) == 9

    audit = {
        "status": "PASS",
        "n_models": 5,
        "n_tasks": 5,
        "n_conditions": 10,
        "n_collection_targets": 15,
        "n_basis_targets": 15,
        "n_causal_targets": 30,
        "registry": str(dst),
        "registry_sha256": sha256_file(dst),
        "runtime_contract_sha256": runtime_sha,
        "legacy_discovery_result_reuse": False,
    }

    (
        awf / "manifests" /
        "awq_formal_registry_preflight.json"
    ).write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )

    print("AWQ_FORMAL_PHASE1_REGISTRY_PASS=true")
    print("collection=15 basis=15 causal=30")


if __name__ == "__main__":
    main()
