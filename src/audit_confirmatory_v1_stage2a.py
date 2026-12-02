#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()

    pre_path = ws / "manifests" / "stage2a_preflight.json"
    pre = load_json(pre_path)
    registry_path = ws / "registry" / "phase_a_condition_registry.json"
    registry = load_json(registry_path)
    if pre["status"] != "PASS" or pre["calibration_input_mode"] != "direct_token_ids":
        raise RuntimeError("Stage2A direct-token preflight not PASS")
    if pre.get("decode_reencode_used") is not False:
        raise RuntimeError("Stage2A preflight unexpectedly used text roundtrip")
    if registry["status"] != "FROZEN" or registry["n_conditions"] != 10:
        raise RuntimeError("condition registry invalid")

    records = []
    seen = set()
    for c in registry["conditions"]:
        cid = c["condition_id"]
        if cid in seen:
            raise RuntimeError(f"duplicate condition_id: {cid}")
        seen.add(cid)
        manifest_path = Path(c["condition_manifest"]).resolve()
        checkpoint = Path(c["checkpoint_dir"]).resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        m = load_json(manifest_path)
        if m["status"] != "PASS" or m["completed"] is not True:
            raise RuntimeError(f"{cid}: quantization not PASS")
        if m["condition_id"] != cid:
            raise RuntimeError(f"{cid}: manifest ID mismatch")
        if m["calibration_input_mode"] != "direct_token_ids" or m.get("decode_reencode_used") is not False:
            raise RuntimeError(f"{cid}: calibration input adapter mismatch")
        if m["reused_quantized_checkpoint"] is not False or m["legacy_result_reuse"] is not False:
            raise RuntimeError(f"{cid}: freshness contract violated")
        if (m["weight_bits"], m["activation_bits"], m["group_size"]) != (4, 16, 128):
            raise RuntimeError(f"{cid}: bit/group contract mismatch")
        if m["sym"] is not True or m["desc_act"] is not False or abs(float(m["damp_percent"]) - 0.1) > 1e-12:
            raise RuntimeError(f"{cid}: GPTQ contract mismatch")
        if m["true_sequential"] is not True or m["checkpoint_format"] != "gptq_v2":
            raise RuntimeError(f"{cid}: sequential/format contract mismatch")
        if m["quantization_backend"] != "torch" or m["reload_backend"] != "torch":
            raise RuntimeError(f"{cid}: backend contract mismatch")
        if m["exact_calibration_token_budget"] != 262144:
            raise RuntimeError(f"{cid}: calibration budget mismatch")
        if m["calibration_token_pack_sha256"] != c["calibration_token_pack_sha256"]:
            raise RuntimeError(f"{cid}: calibration token hash mismatch")
        if sha256_file(Path(c["calibration_token_pack"])) != c["calibration_token_pack_sha256"]:
            raise RuntimeError(f"{cid}: frozen token pack changed after quantization")
        if not m["reload_probe"]["finite"]:
            raise RuntimeError(f"{cid}: reload probe not finite")
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(checkpoint / "config.json")
        if sha256_file(checkpoint / "config.json") != m["checkpoint_config_sha256"]:
            raise RuntimeError(f"{cid}: checkpoint config changed after condition completion")

        records.append({
            "condition_id": cid,
            "model_tag": c["model_tag"],
            "model_revision": c["model_revision"],
            "quantizer": "gptq",
            "weight_bits": 4,
            "activation_bits": 16,
            "group_size": 128,
            "calibration_source": c["calibration_source"],
            "calibration_source_raw_sha256": c["calibration_source_raw_sha256"],
            "calibration_input_mode": "direct_token_ids",
            "calibration_token_pack_sha256": c["calibration_token_pack_sha256"],
            "calibration_token_manifest_sha256": c["calibration_token_manifest_sha256"],
            "checkpoint_dir": str(checkpoint),
            "condition_manifest": str(manifest_path),
            "condition_manifest_sha256": sha256_file(manifest_path),
            "checkpoint_config_sha256": sha256_file(checkpoint / "config.json"),
            "exact_calibration_tokens": 262144,
            "cuda_device": m["cuda_device"],
            "quantization_backend": m["quantization_backend"],
            "gptqmodel_version": m["gptqmodel_version"],
            "slurm_array_job_id": m.get("slurm_array_job_id"),
            "slurm_array_task_id": m.get("slurm_array_task_id"),
            "source_code_sha256": m["source_code_sha256"],
            "reload_probe": m["reload_probe"],
            "status": "PASS",
        })

    if len(records) != 10:
        raise RuntimeError(f"expected 10 records, got {len(records)}")

    catalog = {
        "status": "FROZEN",
        "catalog_version": "stage2a_artifacts_v2_direct_tokens",
        "condition_registry": str(registry_path),
        "condition_registry_sha256": sha256_file(registry_path),
        "stage2a_preflight": str(pre_path),
        "stage2a_preflight_sha256": sha256_file(pre_path),
        "n_quantized_checkpoints": len(records),
        "artifacts": records,
    }
    catalog_path = ws / "registry" / "artifact_catalog_stage2a.json"
    if catalog_path.exists():
        raise RuntimeError(f"Refusing overwrite of existing Stage2A catalog: {catalog_path}")
    write_json(catalog_path, catalog)

    final = {
        "status": "PASS",
        "scientific_verdict": "STAGE2A_TEN_FRESH_GPTQ_W4A16_DIRECT_TOKEN_CHECKPOINTS_FROZEN",
        "n_models": 5,
        "n_calibration_sources": 2,
        "n_quantized_checkpoints": 10,
        "calibration_input_mode": "direct_token_ids",
        "decode_reencode_used": False,
        "legacy_result_reuse": False,
        "all_reused_quantized_checkpoint_false": True,
        "exact_calibration_tokens_each": 262144,
        "condition_registry_sha256": sha256_file(registry_path),
        "artifact_catalog": str(catalog_path),
        "artifact_catalog_sha256": sha256_file(catalog_path),
    }
    write_json(ws / "manifests" / "stage2a_audit.json", final)

    print("=" * 160)
    print("CONFIRMATORY GENERALIZATION V1 — STAGE 2A FINAL AUDIT V2")
    print("conditions = 10")
    for r in records:
        print(r["condition_id"], "gpu=", r["cuda_device"], "checkpoint=", r["checkpoint_dir"])
    print("calibration_input_mode = direct_token_ids")
    print("legacy_result_reuse = false")
    print("SCIENTIFIC_VERDICT = STAGE2A_TEN_FRESH_GPTQ_W4A16_DIRECT_TOKEN_CHECKPOINTS_FROZEN")
    print("CONFIRMATORY_V1_STAGE2A_AUDIT_PASS=true")


if __name__ == "__main__":
    main()
