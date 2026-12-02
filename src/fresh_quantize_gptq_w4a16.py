#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import torch

PROBE_TEXT = (
    "Question: Which number is even?\n"
    "Choices:\nA. 3\nB. 4\n"
    "The correct answer is"
)
N_SEQS = 128
SEQ_LEN = 2048
TOKEN_BUDGET = N_SEQS * SEQ_LEN
ALLOWED_GPU_MARKERS = ("H200", "A100", "L40S")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_token_lists(path: Path):
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise RuntimeError(f"{path}: blank line {line_no}")
            row = json.loads(line)
            if int(row["sequence_id"]) != len(out):
                raise RuntimeError(f"{path}: sequence order mismatch at line {line_no}")
            ids = row["input_ids"]
            if not isinstance(ids, list) or len(ids) != SEQ_LEN or any(not isinstance(x, int) for x in ids):
                raise RuntimeError(f"{path}: invalid token IDs at line {line_no}")
            out.append(ids)
    if len(out) != N_SEQS or sum(map(len, out)) != TOKEN_BUDGET:
        raise RuntimeError(f"{path}: expected {N_SEQS}x{SEQ_LEN} exact frozen tokens")
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def file_inventory(root: Path):
    items = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            items.append({
                "relative_path": str(p.relative_to(root)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p) if p.stat().st_size <= 64 * 1024 * 1024 else None,
            })
    return items


def free_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--condition-index", type=int, required=True)
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    registry_path = ws / "registry" / "phase_a_condition_registry.json"
    registry = load_json(registry_path)
    conditions = registry["conditions"]
    idx = args.condition_index
    if not (0 <= idx < len(conditions)):
        raise ValueError(idx)
    c = conditions[idx]
    if int(c["array_index"]) != idx:
        raise RuntimeError("condition-index mismatch")
    if c.get("calibration_input_mode") != "direct_token_ids":
        raise RuntimeError("condition registry does not use direct token IDs")

    model_path = Path(c["fp_snapshot"]).resolve()
    token_path = Path(c["calibration_token_pack"]).resolve()
    output_dir = Path(c["checkpoint_dir"]).resolve()
    condition_manifest_path = Path(c["condition_manifest"]).resolve()
    condition_root = output_dir.parent

    if output_dir.exists() or condition_manifest_path.exists():
        raise FileExistsError(f"Fresh final Stage2A output already exists: {condition_root}")
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(model_path / "config.json")
    if sha256_file(token_path) != c["calibration_token_pack_sha256"]:
        raise RuntimeError("calibration token-pack hash mismatch")
    token_lists = load_token_lists(token_path)

    if not torch.cuda.is_available():
        raise RuntimeError("Stage2A quantization requires CUDA")
    gpu = torch.cuda.get_device_name(0)
    gpu_upper = gpu.upper()
    if "V100" in gpu_upper or not any(x in gpu_upper for x in ALLOWED_GPU_MARKERS):
        raise RuntimeError(f"GPU outside frozen Stage2A resource policy: {gpu}")

    import gptqmodel
    import transformers
    from gptqmodel import BACKEND, GPTQModel, QuantizeConfig

    if getattr(gptqmodel, "__version__", None) != "2.2.0":
        raise RuntimeError(f"Expected gptqmodel 2.2.0, got {getattr(gptqmodel, '__version__', 'unknown')}")

    job = os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")
    array_task = os.environ.get("SLURM_ARRAY_TASK_ID", "na")
    attempt_id = f"job_{job}_task_{array_task}"
    attempt_root = condition_root / "_attempts" / attempt_id
    temp_output = attempt_root / "model"
    attempt_manifest_path = attempt_root / "attempt_manifest.json"
    if attempt_root.exists():
        raise FileExistsError(f"Attempt already exists: {attempt_root}")
    temp_output.mkdir(parents=True, exist_ok=False)

    script_path = Path(__file__).resolve()
    attempt = {
        "status": "RUNNING",
        "stage": "2A",
        "attempt_id": attempt_id,
        "condition_id": c["condition_id"],
        "condition_index": idx,
        "scientific_output": False,
        "calibration_input_mode": "direct_token_ids",
        "calibration_token_pack": str(token_path),
        "calibration_token_pack_sha256": c["calibration_token_pack_sha256"],
        "exact_calibration_token_budget": TOKEN_BUDGET,
        "quantization_backend": "torch",
        "reload_backend": "torch",
        "code_sha256": sha256_file(script_path),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "started_unix": time.time(),
    }
    write_json(attempt_manifest_path, attempt)

    try:
        qcfg = QuantizeConfig(
            bits=4,
            group_size=128,
            damp_percent=0.1,
            desc_act=False,
            sym=True,
            true_sequential=True,
            format="gptq_v2",
            device="cuda:0",
        )
        model = GPTQModel.load(
            str(model_path),
            quantize_config=qcfg,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.float16,
        )
        model.quantize(
            token_lists,
            calibration_dataset_concat_size=None,
            batch_size=1,
            backend=BACKEND.TORCH,
            auto_gc=True,
        )
        model.save(str(temp_output))
        free_model(model)

        # Native, deterministic TORCH-backend reload probe.
        reloaded = GPTQModel.load(
            str(temp_output),
            backend=BACKEND.TORCH,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.float16,
        )
        tok = reloaded.tokenizer
        probe = tok(PROBE_TEXT, add_special_tokens=False, return_tensors="pt")
        device = reloaded.get_input_embeddings().weight.device
        probe_ids = probe.input_ids.to(device)
        with torch.inference_mode():
            logits = reloaded(input_ids=probe_ids, use_cache=False).logits
        reload_probe = {
            "backend": "torch",
            "shape": list(logits.shape),
            "finite": bool(torch.isfinite(logits).all().detach().cpu()),
            "argmax_last": int(logits[0, -1].argmax().detach().cpu()),
        }
        if not reload_probe["finite"]:
            raise RuntimeError("Fresh GPTQ reload probe produced non-finite logits")
        free_model(reloaded)

        # Promote only after quantize + save + reload all pass.
        condition_root.mkdir(parents=True, exist_ok=True)
        if output_dir.exists():
            raise FileExistsError(output_dir)
        os.replace(temp_output, output_dir)

        final_manifest = {
            "status": "PASS",
            "completed": True,
            "stage": "2A",
            "condition_id": c["condition_id"],
            "array_index": idx,
            "model_tag": c["model_tag"],
            "hf_id": c["hf_id"],
            "model_revision": c["model_revision"],
            "fp_snapshot": str(model_path),
            "fp_config_sha256": c["fp_config_sha256"],
            "quantizer": "GPTQ",
            "weight_bits": 4,
            "activation_bits": 16,
            "group_size": 128,
            "sym": True,
            "desc_act": False,
            "damp_percent": 0.1,
            "true_sequential": True,
            "checkpoint_format": "gptq_v2",
            "batch_size": 1,
            "quantization_backend": "torch",
            "reload_backend": "torch",
            "calibration_source": c["calibration_source"],
            "calibration_source_raw_sha256": c["calibration_source_raw_sha256"],
            "calibration_input_mode": "direct_token_ids",
            "calibration_token_pack": str(token_path),
            "calibration_token_pack_sha256": c["calibration_token_pack_sha256"],
            "calibration_token_manifest_sha256": c["calibration_token_manifest_sha256"],
            "calibration_sequences": N_SEQS,
            "calibration_sequence_length_tokens": SEQ_LEN,
            "exact_calibration_token_budget": TOKEN_BUDGET,
            "decode_reencode_used": False,
            "reused_quantized_checkpoint": False,
            "legacy_result_reuse": False,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "gptqmodel_version": getattr(gptqmodel, "__version__", "unknown"),
            "python_version": platform.python_version(),
            "cuda_device": gpu,
            "cuda_capability": list(torch.cuda.get_device_capability(0)),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "output_dir": str(output_dir),
            "source_code_sha256": sha256_file(script_path),
            "reload_probe": reload_probe,
            "checkpoint_config_sha256": sha256_file(output_dir / "config.json"),
            "file_inventory": file_inventory(output_dir),
            "started_unix": attempt["started_unix"],
            "completed_unix": time.time(),
        }
        write_json(condition_manifest_path, final_manifest)
        attempt.update({
            "status": "PASS_PROMOTED",
            "scientific_output": True,
            "final_checkpoint_dir": str(output_dir),
            "final_condition_manifest": str(condition_manifest_path),
            "completed_unix": time.time(),
        })
        write_json(attempt_manifest_path, attempt)

        print("=" * 150)
        print("CONFIRMATORY V1 — STAGE 2A FRESH GPTQ COMPLETE")
        print("condition_id =", c["condition_id"])
        print("gpu =", gpu)
        print("calibration_input_mode = direct_token_ids")
        print("exact_calibration_tokens =", TOKEN_BUDGET)
        print("reload_probe =", reload_probe)
        print("CONFIRMATORY_V1_STAGE2A_QUANTIZATION_PASS=true")
    except Exception as exc:
        attempt.update({
            "status": "FAILED",
            "scientific_output": False,
            "error_type": type(exc).__name__,
            "error": repr(exc),
            "failed_unix": time.time(),
        })
        write_json(attempt_manifest_path, attempt)
        raise


if __name__ == "__main__":
    main()
