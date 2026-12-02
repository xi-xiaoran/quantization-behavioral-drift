#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
from pathlib import Path

MODELS = (
    "qwen25_7b_instruct",
    "qwen25_14b_instruct",
    "llama31_8b_instruct",
    "mistral7b_instruct_v03",
    "mistral_nemo_instruct_2407",
)
SOURCES = ("c4_v1", "wikitext_v1")
N_SEQS = 128
SEQ_LEN = 2048
TOKEN_BUDGET = N_SEQS * SEQ_LEN


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def write_json_idempotent(path: Path, obj) -> None:
    text = canonical_json(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current != text:
            raise RuntimeError(f"Existing immutable artifact differs from deterministic rebuild: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise RuntimeError(f"{path}: blank line {line_no}")
            rows.append(json.loads(line))
    return rows


def condition_id(model: str, source: str) -> str:
    return f"gptq-w4a16-g128__{model}__calib-{source}"


def verify_stage(ws: Path, stage: int):
    log = ws / "manifests" / f"stage{stage}_audit.log"
    marker = f"CONFIRMATORY_V1_STAGE{stage}_AUDIT_PASS=true"
    if not log.is_file() or marker not in log.read_text(encoding="utf-8"):
        raise RuntimeError(f"Missing {marker}: {log}")


def validate_token_pack(path: Path, manifest: dict, tokenizer_vocab_size: int, model: str, source: str):
    if sha256_file(path) != manifest["sha256"]:
        raise RuntimeError(f"{model}/{source}: token pack sha256 mismatch")
    rows = load_jsonl(path)
    if len(rows) != N_SEQS:
        raise RuntimeError(f"{model}/{source}: expected {N_SEQS} token rows, got {len(rows)}")
    total = 0
    for expected_id, row in enumerate(rows):
        if int(row["sequence_id"]) != expected_id:
            raise RuntimeError(f"{model}/{source}: sequence order changed at {expected_id}")
        ids = row["input_ids"]
        if not isinstance(ids, list) or len(ids) != SEQ_LEN:
            raise RuntimeError(f"{model}/{source}/{expected_id}: expected {SEQ_LEN} token IDs")
        if any((not isinstance(x, int)) or x < 0 or x >= tokenizer_vocab_size for x in ids):
            raise RuntimeError(f"{model}/{source}/{expected_id}: invalid token ID")
        total += len(ids)
    if total != TOKEN_BUDGET:
        raise RuntimeError(f"{model}/{source}: exact token budget mismatch: {total}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--hf-cache", required=True)
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    _ = Path(args.hf_cache).resolve()  # retained for stable CLI / provenance

    verify_stage(ws, 0)
    verify_stage(ws, 1)

    scoring_path = ws / "protocol" / "evaluation_scoring_v1.json"
    quant_contract_path = ws / "protocol" / "stage2a_quantization_contract.json"
    runtime_contract_path = ws / "protocol" / "stage2a_runtime_input_contract.json"
    stage1_path = ws / "manifests" / "stage1_audit.json"
    tokfreeze_path = ws / "data" / "calibration" / "tokenized" / "TOKENIZED_CALIBRATION_FREEZE.json"

    scoring = load_json(scoring_path)
    contract = load_json(quant_contract_path)
    runtime_contract = load_json(runtime_contract_path)
    stage1 = load_json(stage1_path)
    tokfreeze = load_json(tokfreeze_path)

    if scoring["status"] != "FROZEN_BEFORE_CONFIRMATORY_MODEL_RESULTS":
        raise RuntimeError("scoring contract not frozen")
    if contract["status"] != "FROZEN_BEFORE_QUANTIZATION":
        raise RuntimeError("Stage2A quantization contract not frozen")
    if runtime_contract["status"] != "FROZEN_BEFORE_ANY_STAGE2A_GPU_QUANTIZATION":
        raise RuntimeError("Stage2A direct-token runtime contract not frozen")
    if runtime_contract["calibration_input_mode"] != "direct_token_ids":
        raise RuntimeError("Stage2A runtime input mode is not direct_token_ids")
    if stage1["status"] != "PASS" or tokfreeze["status"] != "PASS":
        raise RuntimeError("Stage1 inputs not frozen")

    # Failed v1 text adapter is not a scientific input and must be archived first.
    stale_text = ws / "data" / "calibration" / "gptq_text"
    if stale_text.exists():
        raise RuntimeError(
            f"Failed-v1 GPTQ text adapter still exists: {stale_text}. "
            "Run stage2a_archive_failed_preflight_8176286.py first."
        )

    checkpoint_root = ws / "checkpoints" / "gptq" / "w4a16" / "g128"
    if checkpoint_root.exists():
        raise RuntimeError(f"Stage2A final checkpoint root already exists before preflight: {checkpoint_root}")

    import torch
    import transformers
    import gptqmodel
    from gptqmodel.models.base import BaseGPTQModel
    from transformers import AutoTokenizer

    if getattr(gptqmodel, "__version__", None) != "2.2.0":
        raise RuntimeError(f"Expected gptqmodel 2.2.0, got {getattr(gptqmodel, '__version__', 'unknown')}")
    sig = inspect.signature(BaseGPTQModel.quantize)
    if "calibration_dataset" not in sig.parameters or "batch_size" not in sig.parameters:
        raise RuntimeError(f"Installed GPTQModel quantize API is incompatible: {sig}")

    registry = {
        "status": "FROZEN",
        "registry_version": "phase_a_conditions_v2_direct_token_ids",
        "stage": "2A",
        "n_conditions": len(MODELS) * len(SOURCES),
        "calibration_input_mode": "direct_stage1_frozen_token_ids",
        "contracts": {
            "stage1_audit": str(stage1_path),
            "stage1_audit_sha256": sha256_file(stage1_path),
            "stage2a_quantization_contract": str(quant_contract_path),
            "stage2a_quantization_contract_sha256": sha256_file(quant_contract_path),
            "stage2a_runtime_input_contract": str(runtime_contract_path),
            "stage2a_runtime_input_contract_sha256": sha256_file(runtime_contract_path),
            "evaluation_scoring_contract_sha256": sha256_file(scoring_path),
        },
        "conditions": [],
    }

    label_manifests = {}
    for model in MODELS:
        model_entry = tokfreeze["packs"][model]["c4_v1"]
        hf_id = model_entry["hf_id"]
        revision = model_entry["model_revision"]
        snapshot = model_entry["local_snapshot_path"]
        if not snapshot:
            raise RuntimeError(f"{model}: Stage1 did not freeze local snapshot path")
        snapshot_path = Path(snapshot).resolve()
        if not (snapshot_path / "config.json").is_file():
            raise FileNotFoundError(snapshot_path / "config.json")

        tok = AutoTokenizer.from_pretrained(
            str(snapshot_path), local_files_only=True, trust_remote_code=True, use_fast=True
        )
        label_tokens = {}
        for label in "ABCDEFGHIJKLM":
            ids = tok(" " + label, add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise RuntimeError(f"{model}: label {' '+label!r} is not one token: {ids}")
            label_tokens[label] = int(ids[0])
        label_manifests[model] = {
            "status": "FROZEN",
            "contract_version": "choice_labels_v2_validated_by_stage2a_direct_tokens",
            "model_tag": model,
            "hf_id": hf_id,
            "revision": revision,
            "snapshot": str(snapshot_path),
            "tokenizer_class": tok.__class__.__name__,
            "label_tokens": label_tokens,
        }

        for source in SOURCES:
            token_dir = ws / "data" / "calibration" / "tokenized" / model / source
            token_manifest_path = token_dir / "manifest.json"
            token_path = token_dir / "tokens.jsonl"
            token_manifest = load_json(token_manifest_path)
            freeze_entry = tokfreeze["packs"][model][source]

            if token_manifest["status"] != "FROZEN":
                raise RuntimeError(f"{model}/{source}: token manifest not FROZEN")
            if token_manifest["model_revision"] != revision:
                raise RuntimeError(f"{model}/{source}: model revision mismatch")
            if token_manifest["exact_token_budget"] != TOKEN_BUDGET:
                raise RuntimeError(f"{model}/{source}: wrong token budget")
            if freeze_entry["sha256"] != token_manifest["sha256"]:
                raise RuntimeError(f"{model}/{source}: global token freeze hash mismatch")

            validate_token_pack(token_path, token_manifest, len(tok), model, source)

            cid = condition_id(model, source)
            condition_dir = ws / "checkpoints" / "gptq" / "w4a16" / "g128" / model / source
            registry["conditions"].append({
                "condition_id": cid,
                "array_index": len(registry["conditions"]),
                "model_tag": model,
                "hf_id": hf_id,
                "model_revision": revision,
                "fp_snapshot": str(snapshot_path),
                "fp_config_sha256": sha256_file(snapshot_path / "config.json"),
                "quantizer": "gptq",
                "weight_bits": 4,
                "activation_bits": 16,
                "group_size": 128,
                "calibration_source": source,
                "calibration_source_raw_sha256": token_manifest["source_raw_sha256"],
                "calibration_token_pack": str(token_path),
                "calibration_token_pack_sha256": token_manifest["sha256"],
                "calibration_token_manifest": str(token_manifest_path),
                "calibration_token_manifest_sha256": sha256_file(token_manifest_path),
                "exact_calibration_tokens": TOKEN_BUDGET,
                "calibration_sequences": N_SEQS,
                "calibration_sequence_length_tokens": SEQ_LEN,
                "calibration_input_mode": "direct_token_ids",
                "checkpoint_dir": str(condition_dir / "model"),
                "condition_manifest": str(condition_dir / "condition_manifest.json"),
            })

    for i, c in enumerate(registry["conditions"]):
        if c["array_index"] != i:
            raise RuntimeError("condition array index corruption")

    # All validation is complete before installing deterministic Stage2A metadata.
    label_dir = ws / "protocol" / "model_choice_labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    for model, obj in label_manifests.items():
        write_json_idempotent(label_dir / f"{model}.json", obj)

    reg_path = ws / "registry" / "phase_a_condition_registry.json"
    write_json_idempotent(reg_path, registry)

    runtime = {
        "status": "PASS",
        "preflight_version": "stage2a_preflight_v2_direct_tokens",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gptqmodel": getattr(gptqmodel, "__version__", "unknown"),
        "gptqmodel_quantize_signature": str(sig),
        "cuda_available_on_cpu_preflight": bool(torch.cuda.is_available()),
        "condition_registry_sha256": sha256_file(reg_path),
        "scoring_contract_sha256": sha256_file(scoring_path),
        "stage2a_contract_sha256": sha256_file(quant_contract_path),
        "stage2a_runtime_input_contract_sha256": sha256_file(runtime_contract_path),
        "direct_token_packs_validated": len(MODELS) * len(SOURCES),
        "calibration_input_mode": "direct_token_ids",
        "decode_reencode_used": False,
        "exact_tokens_each": TOKEN_BUDGET,
        "legacy_result_reuse": False,
    }
    write_json_idempotent(ws / "manifests" / "stage2a_preflight.json", runtime)

    print("=" * 150)
    print("CONFIRMATORY V1 — STAGE 2A PREFLIGHT V2 DIRECT TOKENS")
    print("conditions =", registry["n_conditions"])
    print("direct_token_packs_validated =", runtime["direct_token_packs_validated"])
    print("exact_tokens_each =", TOKEN_BUDGET)
    print("decode_reencode_used = false")
    print("gptqmodel =", runtime["gptqmodel"])
    print("legacy_result_reuse = false")
    print("CONFIRMATORY_V1_STAGE2A_PREFLIGHT_PASS=true")


if __name__ == "__main__":
    main()
