#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


W_BITS = 4
A_BITS = 16
GROUP_SIZE = 128
ZERO_POINT = True
MAX_INT = 2**W_BITS - 1
MIN_INT = 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def get_blocks(model):
    core = getattr(model, "model", None)
    if core is None:
        raise RuntimeError("model has no .model")

    layers = getattr(core, "layers", None)
    if layers is None:
        raise RuntimeError("model.model has no .layers")

    return layers


@torch.no_grad()
def rtn_quantize_weight_inplace(w: torch.Tensor) -> None:
    if w.ndim != 2:
        raise RuntimeError(f"expected 2D linear weight, got {tuple(w.shape)}")

    if w.shape[-1] % GROUP_SIZE != 0:
        raise RuntimeError(
            f"in_features={w.shape[-1]} not divisible by group_size={GROUP_SIZE}"
        )

    original_shape = tuple(w.shape)
    q = w.reshape(-1, GROUP_SIZE)

    max_val = q.amax(dim=1, keepdim=True)
    min_val = q.amin(dim=1, keepdim=True)

    scales = (max_val - min_val).clamp(min=1e-5) / MAX_INT
    zeros = (-torch.round(min_val / scales)).clamp_(MIN_INT, MAX_INT)

    # Exact group-wise asymmetric round-to-nearest fake quantization:
    #   q_int = clamp(round(w / scale) + zero, 0, 15)
    #   w_hat = (q_int - zero) * scale
    (
        q.div_(scales)
         .round_()
         .add_(zeros)
         .clamp_(MIN_INT, MAX_INT)
         .sub_(zeros)
         .mul_(scales)
    )

    if torch.isnan(q).any() or torch.isinf(q).any():
        raise RuntimeError("RTN produced non-finite weights")

    if tuple(w.shape) != original_shape:
        raise RuntimeError("weight shape changed")


def inventory(root: Path):
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        out.append({
            "relative_path": str(p.relative_to(root)),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition-registry", required=True)
    ap.add_argument("--condition-index", type=int, required=True)
    args = ap.parse_args()

    registry_path = Path(args.condition_registry).resolve()
    reg = json.load(open(registry_path))

    c = next(
        x for x in reg["conditions"]
        if int(x["condition_index"]) == int(args.condition_index)
    )

    if str(c["quantizer"]).lower() != "rtn":
        raise RuntimeError(c)

    checkpoint = Path(c["checkpoint_dir"]).resolve()
    manifest_path = Path(c["condition_manifest"]).resolve()

    if checkpoint.exists():
        raise RuntimeError(f"fresh RTN checkpoint already exists: {checkpoint}")

    if manifest_path.exists():
        raise RuntimeError(f"fresh RTN manifest already exists: {manifest_path}")

    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    job = os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")
    tmp_checkpoint = checkpoint.with_name(
        checkpoint.name + f".tmp_{job}"
    )

    if tmp_checkpoint.exists():
        raise RuntimeError(f"temporary checkpoint exists: {tmp_checkpoint}")

    started = time.time()

    model = AutoModelForCausalLM.from_pretrained(
        c["fp_snapshot"],
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        c["fp_snapshot"],
        local_files_only=True,
        trust_remote_code=True,
        use_fast=True,
    )

    blocks = get_blocks(model)

    if len(blocks) != int(c["num_hidden_layers"]):
        raise RuntimeError(
            f"layer-count mismatch {len(blocks)} != {c['num_hidden_layers']}"
        )

    n_linears = 0
    n_weight_elements = 0

    for layer_index, block in enumerate(blocks):
        for name, module in block.named_modules():
            if not isinstance(module, nn.Linear):
                continue

            if module.weight is None:
                continue

            rtn_quantize_weight_inplace(module.weight.data)

            n_linears += 1
            n_weight_elements += module.weight.numel()

        print(
            f"RTN_LAYER_PASS=true "
            f"layer={layer_index} "
            f"total_quantized_linears={n_linears}",
            flush=True,
        )

    if n_linears <= 0:
        raise RuntimeError("no transformer-block Linear modules quantized")

    tmp_checkpoint.mkdir(parents=True, exist_ok=False)

    model.save_pretrained(
        tmp_checkpoint,
        safe_serialization=True,
        max_shard_size="4GB",
    )

    tokenizer.save_pretrained(tmp_checkpoint)

    del model
    torch.cuda.empty_cache()

    os.replace(tmp_checkpoint, checkpoint)

    ###########################################################################
    # Independent ordinary-HF reload probe.
    ###########################################################################

    probe_model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )

    probe_tok = AutoTokenizer.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=True,
        use_fast=True,
    )

    probe_model.eval()
    probe_model.config.use_cache = False

    probe_blocks = get_blocks(probe_model)

    fired = {"value": False}

    def hook(_module, _args):
        fired["value"] = True

    handle = probe_blocks[0].register_forward_pre_hook(hook)

    ids = probe_tok(
        "RTN deterministic reload probe.",
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to("cuda:0")

    with torch.no_grad():
        logits = probe_model(
            input_ids=ids,
            use_cache=False,
        ).logits

    handle.remove()

    finite = bool(torch.isfinite(logits).all().item())

    if not finite:
        raise RuntimeError("reload probe logits are not finite")

    if not fired["value"]:
        raise RuntimeError("reload probe layer-0 prehook did not fire")

    reload_probe = {
        "backend": "transformers_hf_fake_quant",
        "finite": finite,
        "shape": list(logits.shape),
        "argmax_last": int(logits[0, -1].argmax().item()),
        "num_transformer_layers": len(probe_blocks),
        "layer0_pre_hook_fired": fired["value"],
        "embedding_device": str(
            probe_model.get_input_embeddings().weight.device
        ),
    }

    del probe_model
    torch.cuda.empty_cache()

    manifest = {
        "status": "PASS",
        "completed": True,
        "stage": "RTN_W4",

        "condition_index": int(c["condition_index"]),
        "condition_id": c["condition_id"],

        "model_tag": c["model_tag"],
        "hf_id": c["hf_id"],
        "fp_snapshot": c["fp_snapshot"],
        "model_revision": c["model_revision"],

        "quantizer": "RTN",
        "weight_bits": W_BITS,
        "activation_bits": A_BITS,
        "group_size": GROUP_SIZE,
        "zero_point": ZERO_POINT,

        "rounding": "round_to_nearest",
        "calibration_source": "na",
        "calibration_used": False,
        "calibration_input_mode": "none",

        "activation_aware_scaling": False,
        "hessian_used": False,
        "optimization_used": False,

        "storage_semantics": "dequantized_fake_quant",
        "quantized_scope":
            "all torch.nn.Linear modules inside model.model.layers only",

        "quantized_linear_count": n_linears,
        "quantized_weight_elements": n_weight_elements,

        "checkpoint_dir": str(checkpoint),
        "checkpoint_config_sha256":
            sha256_file(checkpoint / "config.json"),

        "file_inventory": inventory(checkpoint),

        "legacy_result_reuse": False,
        "reused_quantized_checkpoint": False,
        "decode_reencode_used": False,

        "technical_smoke": bool(reg.get("technical_smoke", False)),
        "scientific_output": bool(reg.get("scientific_output", False)),

        "reload_probe": reload_probe,

        "source_code_sha256":
            sha256_file(Path(__file__).resolve()),

        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,

        "cuda_device":
            torch.cuda.get_device_name(0),
        "cuda_capability":
            list(torch.cuda.get_device_capability(0)),

        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),

        "started_unix": started,
        "completed_unix": time.time(),
    }

    atomic_json(manifest_path, manifest)

    print("RTN_W4_QUANTIZATION_PASS=true")
    print("condition_id=", c["condition_id"])
    print("quantized_linear_count=", n_linears)
    print("checkpoint=", checkpoint)
    print("manifest=", manifest_path)


if __name__ == "__main__":
    main()
