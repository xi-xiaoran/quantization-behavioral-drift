#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path

from rc_common import RC, formal_registry, load_json, save_json, sha256_file

def check_manifest(path: Path, label: str):
    if not path.is_file():
        raise RuntimeError(f"missing {label}: {path}")
    x = load_json(path)
    if x.get("status") != "PASS":
        raise RuntimeError(f"not PASS {label}: {path}")
    return x

def main():
    freg = formal_registry()
    counts = {
        "A_jacobian": 0,
        "A_causal": 0,
        "B_spectral": 0,
        "B_causal": 0,
        "C_collection": 0,
        "C_native_basis": 0,
        "C_causal": 0,
    }

    for m in freg["models"]:
        check_manifest(
            RC / "A_readout_geometry/intermediate/jacobian_cache" / m["model_tag"] / "manifest.json",
            "A_jacobian",
        )
        counts["A_jacobian"] += 1
        check_manifest(
            RC / "C_full_vocab/bases/native" / m["model_tag"] / "manifest.json",
            "C_native_basis",
        )
        counts["C_native_basis"] += 1

    for t in freg["B_spectral_targets"]:
        check_manifest(
            RC / "B_basis_sensitivity/bases/spectral_cache" / t["target_id"] / "manifest.json",
            "B_spectral",
        )
        counts["B_spectral"] += 1

    for t in freg["C_collection_targets"]:
        check_manifest(
            RC / "C_full_vocab/collection" / t["target_id"] / "manifest.json",
            "C_collection",
        )
        counts["C_collection"] += 1

    for c in freg["condition_layer_cells"]:
        qz, cid, layer = c["quantizer"], c["condition_id"], int(c["layer"])
        check_manifest(
            RC / "A_readout_geometry/results/raw" / qz / cid / f"layer_{layer}" / "manifest.json",
            "A_causal",
        )
        counts["A_causal"] += 1
        check_manifest(
            RC / "B_basis_sensitivity/causal" / qz / cid / f"layer_{layer}" / "manifest.json",
            "B_causal",
        )
        counts["B_causal"] += 1
        check_manifest(
            RC / "C_full_vocab/causal" / qz / cid / f"layer_{layer}" / "manifest.json",
            "C_causal",
        )
        counts["C_causal"] += 1

    expected = {
        "A_jacobian": 5,
        "A_causal": 75,
        "B_spectral": 30,
        "B_causal": 75,
        "C_collection": 30,
        "C_native_basis": 5,
        "C_causal": 75,
    }
    if counts != expected:
        raise RuntimeError(f"count mismatch: {counts} != {expected}")

    observed = RC / "final_package/observed_tables/SUMMARY_COUNTS.json"
    check_manifest(observed, "observed_summary")

    contracts = [
        RC / "A_readout_geometry/protocol/formal_contract_v1.json",
        RC / "B_basis_sensitivity/protocol/formal_contract_v1.json",
        RC / "B_basis_sensitivity/protocol/cartesian_configs_v1.json",
        RC / "C_full_vocab/protocol/formal_contract_v1.json",
        RC / "shared/SMOKE_FINAL_AUDIT.json",
        RC / "shared/formal_registry_v1.json",
    ]
    contract_hashes = {str(p.relative_to(RC)): sha256_file(p) for p in contracts}

    out = {
        "status": "PASS",
        "protocol": "reviewer_controls_v1_formal",
        "artifact_counts": counts,
        "expected_counts": expected,
        "contract_sha256": contract_hashes,
        "observed_summary": str(observed),
        "note": "All formal raw artifacts are complete. 5000-replicate inferential statistics remain a frozen post-audit analysis step and must be completed before manuscript use."
    }
    save_json(RC / "final_package/FORMAL_RAW_COMPLETE_AUDIT.json", out)
    print(json.dumps(out, indent=2))
    print("FORMAL_RAW_COMPLETE_AUDIT_PASS=true")

if __name__ == "__main__":
    main()
