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
from transformers import AutoTokenizer

N_SEQS = 128
SEQ_LEN = 2048
TOKEN_BUDGET = N_SEQS * SEQ_LEN
PROBE_TEXT = "Quantization preserves useful language modeling behavior."
ALLOWED_GPU_MARKERS = ("H200", "A100")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def load_token_lists(path: Path):
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise RuntimeError(f"{path}: blank line {line_no}")
            row = json.loads(line)
            if int(row["sequence_id"]) != len(out):
                raise RuntimeError(
                    f"{path}: sequence order mismatch at line {line_no}"
                )
            ids = row["input_ids"]
            if (
                not isinstance(ids, list)
                or len(ids) != SEQ_LEN
                or any(not isinstance(x, int) for x in ids)
            ):
                raise RuntimeError(
                    f"{path}: invalid token IDs at line {line_no}"
                )
            out.append(ids)

    if len(out) != N_SEQS:
        raise RuntimeError(f"{path}: expected {N_SEQS} sequences")
    if sum(map(len, out)) != TOKEN_BUDGET:
        raise RuntimeError(f"{path}: token budget mismatch")

    return out


def file_inventory(root: Path):
    items = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            items.append({
                "relative_path": str(p.relative_to(root)),
                "bytes": p.stat().st_size,
                "sha256": (
                    sha256_file(p)
                    if p.stat().st_size <= 64 * 1024 * 1024
                    else None
                ),
            })
    return items


def free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--condition-index", required=True, type=int)
    ap.add_argument(
        "--registry",
        default="registry/phase_awq_w4_condition_registry.json",
    )
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()

    registry_path = Path(args.registry)
    if not registry_path.is_absolute():
        registry_path = ws / registry_path

    reg = load_json(registry_path)
    conditions = reg["conditions"]

    idx = int(args.condition_index)
    if not 0 <= idx < len(conditions):
        raise ValueError(idx)

    c = conditions[idx]
    if int(c["array_index"]) != idx:
        raise RuntimeError("condition-index mismatch")

    if c["quantizer"].lower() != "awq":
        raise RuntimeError(c["quantizer"])

    if c.get("calibration_input_mode") != "direct_token_ids":
        raise RuntimeError("AWQ registry does not use direct token IDs")

    model_path = Path(c["fp_snapshot"]).resolve()
    token_path = Path(c["calibration_token_pack"]).resolve()

    output_dir = Path(c["checkpoint_dir"]).resolve()
    manifest_path = Path(c["condition_manifest"]).resolve()
    condition_root = output_dir.parent

    if output_dir.exists() or manifest_path.exists():
        raise FileExistsError(
            f"Fresh AWQ output already exists: {condition_root}"
        )

    if sha256_file(token_path) != c["calibration_token_pack_sha256"]:
        raise RuntimeError("calibration token-pack hash mismatch")

    token_lists = load_token_lists(token_path)

    if not torch.cuda.is_available():
        raise RuntimeError("AWQ quantization requires CUDA")

    gpu = torch.cuda.get_device_name(0)
    gu = gpu.upper()
    if not any(x in gu for x in ALLOWED_GPU_MARKERS):
        raise RuntimeError(f"GPU outside AWQ resource policy: {gpu}")
    if "V100" in gu:
        raise RuntimeError(f"V100 forbidden: {gpu}")

    import awq
    import transformers
    from awq import AutoAWQForCausalLM

    if getattr(awq, "__version__", None) != "0.2.9":
        raise RuntimeError(
            f"Expected AutoAWQ 0.2.9, got "
            f"{getattr(awq, '__version__', 'unknown')}"
        )

    if transformers.__version__ != "4.51.3":
        raise RuntimeError(
            f"Expected transformers 4.51.3, got "
            f"{transformers.__version__}"
        )

    job = os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")
    task = os.environ.get("SLURM_ARRAY_TASK_ID", "na")
    attempt_id = f"job_{job}_task_{task}"

    attempt_root = condition_root / "_attempts" / attempt_id
    temp_output = attempt_root / "model"
    attempt_manifest = attempt_root / "attempt_manifest.json"

    if attempt_root.exists():
        raise FileExistsError(attempt_root)

    temp_output.mkdir(parents=True, exist_ok=False)

    script_path = Path(__file__).resolve()

    attempt = {
        "status": "RUNNING",
        "stage": "AWQ_W4",
        "attempt_id": attempt_id,
        "condition_id": c["condition_id"],
        "condition_index": idx,
        "scientific_output": False,
        "calibration_input_mode": "direct_token_ids",
        "calibration_token_pack": str(token_path),
        "calibration_token_pack_sha256":
            c["calibration_token_pack_sha256"],
        "exact_calibration_token_budget": TOKEN_BUDGET,
        "code_sha256": sha256_file(script_path),
        "started_unix": time.time(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    write_json(attempt_manifest, attempt)

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True,
            trust_remote_code=True,
            use_fast=True,
        )

        # Load FP model using AutoAWQ's canonical factory.
        model = AutoAWQForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=torch.float16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            use_cache=False,
        )

        quant_config = {
            "zero_point": True,
            "q_group_size": 128,
            "w_bit": 4,
            "version": "GEMM",
        }

        # IMPORTANT:
        # calib_data is List[List[int]], therefore no decode/re-encode.
        model.quantize(
            tokenizer=tokenizer,
            quant_config=quant_config,
            calib_data=token_lists,
            duo_scaling=True,
            apply_clip=True,
            n_parallel_calib_samples=1,
            max_calib_samples=N_SEQS,
            max_calib_seq_len=SEQ_LEN,
        )

        model.save_quantized(
            str(temp_output),
            safetensors=True,
            shard_size="5GB",
        )
        tokenizer.save_pretrained(str(temp_output))

        del model
        free_cuda()

        # Independent native AutoAWQ reload.
        reloaded_wrapper = AutoAWQForCausalLM.from_quantized(
            str(temp_output),
            fuse_layers=False,
            use_exllama=False,
            use_exllama_v2=False,
            batch_size=1,
            safetensors=True,
            device_map={"": 0},
        )

        # Causal pipeline will use underlying HF model.
        reloaded = reloaded_wrapper.model
        reloaded.eval()
        reloaded.config.use_cache = False

        probe = tokenizer(
            PROBE_TEXT,
            add_special_tokens=False,
            return_tensors="pt",
        )

        device = reloaded.get_input_embeddings().weight.device
        ids = probe.input_ids.to(device)

        with torch.inference_mode():
            logits = reloaded(
                input_ids=ids,
                use_cache=False,
            ).logits

        finite = bool(torch.isfinite(logits).all().detach().cpu())

        # Critical structural hook probe.
        backbone = reloaded.model
        layers = backbone.layers
        n_layers = len(layers)

        seen = {"ok": False}

        def hook(_module, _inputs):
            seen["ok"] = True

        h = layers[0].register_forward_pre_hook(hook)
        with torch.inference_mode():
            _ = reloaded(input_ids=ids, use_cache=False)
        h.remove()

        reload_probe = {
            "backend": "autoawq",
            "fuse_layers": False,
            "underlying_model_type":
                f"{type(reloaded).__module__}.{type(reloaded).__name__}",
            "shape": list(logits.shape),
            "finite": finite,
            "argmax_last":
                int(logits[0, -1].argmax().detach().cpu()),
            "num_transformer_layers": n_layers,
            "layer0_pre_hook_fired": bool(seen["ok"]),
            "embedding_device": str(device),
        }

        if not finite:
            raise RuntimeError("AWQ reload produced non-finite logits")
        if not seen["ok"]:
            raise RuntimeError(
                "AWQ layer pre-hook did not fire; causal semantics unsafe"
            )

        del reloaded
        del reloaded_wrapper
        free_cuda()

        # Promote only after quantize/save/reload/hook all PASS.
        condition_root.mkdir(parents=True, exist_ok=True)

        if output_dir.exists():
            raise FileExistsError(output_dir)

        os.replace(temp_output, output_dir)

        final_manifest = {
            "status": "PASS",
            "completed": True,
            "stage": "AWQ_W4",
            "condition_id": c["condition_id"],
            "array_index": idx,
            "model_tag": c["model_tag"],
            "hf_id": c["hf_id"],
            "model_revision": c["model_revision"],
            "fp_snapshot": str(model_path),
            "fp_config_sha256": c["fp_config_sha256"],

            "quantizer": "AWQ",
            "weight_bits": 4,
            "activation_bits": 16,
            "group_size": 128,
            "zero_point": True,
            "version": "GEMM",
            "duo_scaling": True,
            "apply_clip": True,

            "calibration_source": c["calibration_source"],
            "calibration_source_raw_sha256":
                c["calibration_source_raw_sha256"],
            "calibration_input_mode": "direct_token_ids",
            "calibration_token_pack": str(token_path),
            "calibration_token_pack_sha256":
                c["calibration_token_pack_sha256"],
            "calibration_token_manifest_sha256":
                c["calibration_token_manifest_sha256"],
            "calibration_sequences": N_SEQS,
            "calibration_sequence_length_tokens": SEQ_LEN,
            "exact_calibration_token_budget": TOKEN_BUDGET,
            "decode_reencode_used": False,

            "reused_quantized_checkpoint": False,
            "legacy_result_reuse": False,

            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "autoawq_version":
                getattr(awq, "__version__", "unknown"),
            "python_version": platform.python_version(),
            "cuda_device": gpu,
            "cuda_capability":
                list(torch.cuda.get_device_capability(0)),

            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_job_id":
                os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id":
                os.environ.get("SLURM_ARRAY_TASK_ID"),

            "output_dir": str(output_dir),
            "source_code_sha256": sha256_file(script_path),
            "reload_probe": reload_probe,
            "checkpoint_config_sha256":
                sha256_file(output_dir / "config.json"),
            "file_inventory": file_inventory(output_dir),

            "started_unix": attempt["started_unix"],
            "completed_unix": time.time(),
        }

        write_json(manifest_path, final_manifest)

        attempt.update({
            "status": "PASS_PROMOTED",
            "scientific_output": True,
            "final_checkpoint_dir": str(output_dir),
            "final_condition_manifest": str(manifest_path),
            "completed_unix": time.time(),
        })
        write_json(attempt_manifest, attempt)

        print("=" * 120)
        print("AWQ W4 DIRECT-TOKEN QUANTIZATION COMPLETE")
        print("condition_id =", c["condition_id"])
        print("gpu =", gpu)
        print("reload_probe =", reload_probe)
        print("AWQ_W4_QUANTIZATION_SMOKE_PASS=true")

    except Exception as exc:
        attempt.update({
            "status": "FAILED",
            "scientific_output": False,
            "error_type": type(exc).__name__,
            "error": repr(exc),
            "failed_unix": time.time(),
        })
        write_json(attempt_manifest, attempt)
        raise


if __name__ == "__main__":
    main()
