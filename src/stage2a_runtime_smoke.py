#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch

SEQ_LEN = 2048
ALLOWED_GPU_MARKERS = ("H200", "A100", "L40S")
PROBE_TEXT = "Question: Which number is even?\nChoices:\nA. 3\nB. 4\nThe correct answer is"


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


def first_sequence(path: Path):
    with path.open("r", encoding="utf-8") as f:
        row = json.loads(next(f))
    ids = row["input_ids"]
    if int(row["sequence_id"]) != 0 or len(ids) != SEQ_LEN or any(not isinstance(x, int) for x in ids):
        raise RuntimeError("smoke calibration row 0 invalid")
    return ids


def free_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--condition-index", type=int, default=0)
    ap.add_argument("--cleanup-model-on-pass", action="store_true")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()

    pre = load_json(ws / "manifests" / "stage2a_preflight.json")
    if pre["status"] != "PASS" or pre["calibration_input_mode"] != "direct_token_ids":
        raise RuntimeError("Stage2A v2 preflight not PASS")
    registry = load_json(ws / "registry" / "phase_a_condition_registry.json")
    c = registry["conditions"][args.condition_index]

    token_path = Path(c["calibration_token_pack"])
    if sha256_file(token_path) != c["calibration_token_pack_sha256"]:
        raise RuntimeError("smoke token pack hash mismatch")
    ids = first_sequence(token_path)

    if not torch.cuda.is_available():
        raise RuntimeError("runtime smoke requires CUDA")
    gpu = torch.cuda.get_device_name(0)
    up = gpu.upper()
    if "V100" in up or not any(x in up for x in ALLOWED_GPU_MARKERS):
        raise RuntimeError(f"GPU outside Stage2A policy: {gpu}")

    import gptqmodel
    from gptqmodel import BACKEND, GPTQModel, QuantizeConfig

    job = os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")
    smoke_root = ws / "outputs" / "stage2a_runtime_smoke" / f"condition_{args.condition_index}__job_{job}"
    if smoke_root.exists():
        raise FileExistsError(smoke_root)
    model_out = smoke_root / "model"
    model_out.mkdir(parents=True, exist_ok=False)
    manifest_path = smoke_root / "smoke_manifest.json"

    manifest = {
        "status": "RUNNING",
        "scientific_output": False,
        "purpose": "API/save/reload smoke only; never enters Phase-1 scientific registry",
        "condition_id_reference": c["condition_id"],
        "condition_index_reference": args.condition_index,
        "calibration_rows_used": 1,
        "calibration_tokens_used": SEQ_LEN,
        "calibration_token_pack_sha256": c["calibration_token_pack_sha256"],
        "quantization_backend": "torch",
        "reload_backend": "torch",
        "gpu": gpu,
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "started_unix": time.time(),
    }
    write_json(manifest_path, manifest)

    try:
        qcfg = QuantizeConfig(
            bits=4, group_size=128, damp_percent=0.1, desc_act=False,
            sym=True, true_sequential=True, format="gptq_v2", device="cuda:0"
        )
        model = GPTQModel.load(
            c["fp_snapshot"], quantize_config=qcfg, trust_remote_code=True,
            local_files_only=True, torch_dtype=torch.float16
        )
        model.quantize([ids], calibration_dataset_concat_size=None, batch_size=1, backend=BACKEND.TORCH, auto_gc=True)
        model.save(str(model_out))
        free_model(model)

        reloaded = GPTQModel.load(
            str(model_out), backend=BACKEND.TORCH, trust_remote_code=True,
            local_files_only=True, torch_dtype=torch.float16
        )
        tok = reloaded.tokenizer
        probe = tok(PROBE_TEXT, add_special_tokens=False, return_tensors="pt")
        device = reloaded.get_input_embeddings().weight.device
        with torch.inference_mode():
            logits = reloaded(input_ids=probe.input_ids.to(device), use_cache=False).logits
        finite = bool(torch.isfinite(logits).all().detach().cpu())
        probe_summary = {"shape": list(logits.shape), "finite": finite, "argmax_last": int(logits[0, -1].argmax().detach().cpu())}
        if not finite:
            raise RuntimeError("smoke reload produced non-finite logits")
        free_model(reloaded)

        manifest.update({
            "status": "PASS",
            "reload_probe": probe_summary,
            "saved_config_sha256": sha256_file(model_out / "config.json"),
            "completed_unix": time.time(),
            "cleanup_model_on_pass": bool(args.cleanup_model_on_pass),
        })
        write_json(manifest_path, manifest)
        if args.cleanup_model_on_pass:
            shutil.rmtree(model_out)
            manifest["scratch_model_deleted_after_pass"] = True
            write_json(manifest_path, manifest)
        print("STAGE2A_RUNTIME_SMOKE_PASS=true")
        print("condition_reference=", c["condition_id"])
        print("gpu=", gpu)
        print("reload_probe=", probe_summary)
        print("scientific_output=false")
    except Exception as exc:
        manifest.update({"status": "FAILED", "error_type": type(exc).__name__, "error": repr(exc), "failed_unix": time.time()})
        write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
