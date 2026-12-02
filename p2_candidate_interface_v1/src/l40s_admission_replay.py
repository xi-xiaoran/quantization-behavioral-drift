#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/path/to/root")
PROJ = ROOT / "workspace"
OV = PROJ / "open_vocab_v1"
MECH = OV / "mechanism_v1"
P2 = PROJ / "p2_candidate_interface_v1"

import sys
sys.path.insert(0, str(MECH / "src"))

from ov_common import (  # noqa: E402
    TASKS,
    aligned_folds,
    get_causal_target,
    get_quant_registry,
    load_collection,
    load_quant_modules,
    load_token_cache,
    mechanism_contract,
    mechanism_registry,
    run_o1_aligned_patch_subset,
    stratified_limit_indices,
)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def save_result(p: Path, x: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(x, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, p)

ap = argparse.ArgumentParser()
ap.add_argument("--cell-index", type=int, default=20)
args = ap.parse_args()

worker = Path(__file__).resolve()
out = P2 / "admission" / "l40s" / f"cell_{args.cell_index}.json"

result = {
    "status": "RUNNING",
    "cell_index": args.cell_index,
    "worker_sha256": sha256_file(worker),
    "host": os.uname().nodename,
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "torch_version": torch.__version__,
    "torch_cuda_version": torch.version.cuda,
}

try:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    gpu = torch.cuda.get_device_name(0)
    result["gpu"] = gpu
    result["gpu_memory_total_bytes"] = torch.cuda.get_device_properties(0).total_memory

    if "L40S" not in gpu:
        raise RuntimeError(f"admission must run on L40S, got {gpu}")

    reg = mechanism_registry()
    contract = mechanism_contract()
    cell = reg["cells"][args.cell_index]

    if cell["quantizer"] != "gptq":
        raise RuntimeError(f"expected GPTQ cell, got {cell['quantizer']}")
    if int(cell["depth_index"]) != 2:
        raise RuntimeError(f"expected final sampled depth, got {cell['depth_index']}")

    model_tag = cell["model_tag"]
    condition_id = cell["condition_id"]
    layer = int(cell["layer"])

    result.update({
        "model_tag": model_tag,
        "condition_id": condition_id,
        "layer": layer,
        "fp_target_id": cell["fp_target_id"],
        "q_target_id": cell["q_target_id"],
    })

    print(
        "L40S_ADMISSION_START",
        f"cell={args.cell_index}",
        f"model={model_tag}",
        f"condition={condition_id}",
        f"layer={layer}",
        f"gpu={gpu}",
        flush=True,
    )

    qreg = get_quant_registry("gptq")
    causal, pipe = load_quant_modules("gptq")
    target = get_causal_target(qreg, condition_id, layer)

    torch.cuda.reset_peak_memory_stats()

    # Intentionally use the same loader semantics as the formal causal worker:
    # FP and Q must coexist successfully.
    fp, q, tok, _m, _c = causal.load_models(qreg, target)

    result["load_models_pass"] = True
    result["peak_after_load_bytes"] = int(torch.cuda.max_memory_allocated())

    fp.eval()
    q.eval()
    fp.config.use_cache = False
    q.config.use_cache = False

    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError("no pad/eos")
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    mf = int(contract["smoke"]["causal_max_flips_per_task"])
    ms = int(contract["smoke"]["causal_max_stable_per_task"])
    source_bs = int(contract["execution"]["causal_row_batch"])
    method_bs = int(contract["execution"]["causal_method_batch"])

    if source_bs != 8:
        raise RuntimeError(f"unexpected formal source batch size {source_bs}")

    task_results = {}
    total_checked = 0
    total_bad_fp = 0
    total_bad_q = 0

    for task in TASKS:
        fc = load_collection(cell["fp_target_id"], task)
        qc = load_collection(cell["q_target_id"], task)

        if fc["row_ids"] != qc["row_ids"]:
            raise RuntimeError(f"row mismatch: {task}")

        tc = load_token_cache(model_tag, task)
        if tc["row_ids"] != fc["row_ids"]:
            raise RuntimeError(f"token cache mismatch: {task}")

        folds = aligned_folds(task, fc["row_ids"])

        fp_pred = fc["behavior"]["pred_token_id"].numpy().astype(np.int64)
        q_pred = qc["behavior"]["pred_token_id"].numpy().astype(np.int64)

        flips = np.nonzero(fp_pred != q_pred)[0].astype(np.int64)
        stable = np.nonzero(fp_pred == q_pred)[0].astype(np.int64)

        flip_idx = stratified_limit_indices(flips, folds, mf)
        stable_idx = stratified_limit_indices(stable, folds, ms)

        main_idx = np.asarray(
            sorted(set(flip_idx.tolist() + stable_idx.tolist())),
            dtype=np.int64,
        )

        d_fp = int(fc["states"][layer].shape[1])
        d_q = int(qc["states"][layer].shape[1])
        if d_fp != d_q:
            raise RuntimeError(f"state dim mismatch {task}: {d_fp} vs {d_q}")

        # Exact zero patch through the SAME formal causal patch engine.
        zeros = torch.zeros(
            (len(main_idx), 1, d_fp),
            dtype=torch.float32,
        )

        got_q = run_o1_aligned_patch_subset(
            q,
            pipe,
            tc["token_lists"],
            main_idx.tolist(),
            layer,
            zeros,
            pad_id,
            source_batch_size=source_bs,
            method_batch=method_bs,
        )[:, 0].numpy().astype(np.int64)

        got_fp = run_o1_aligned_patch_subset(
            fp,
            pipe,
            tc["token_lists"],
            main_idx.tolist(),
            layer,
            zeros,
            pad_id,
            source_batch_size=source_bs,
            method_batch=method_bs,
        )[:, 0].numpy().astype(np.int64)

        bad_q = np.nonzero(got_q != q_pred[main_idx])[0]
        bad_fp = np.nonzero(got_fp != fp_pred[main_idx])[0]

        task_results[task] = {
            "checked": int(len(main_idx)),
            "natural_flips_total": int(len(flips)),
            "selected_flips": int(len(flip_idx)),
            "selected_stable": int(len(stable_idx)),
            "q_mismatches": int(len(bad_q)),
            "fp_mismatches": int(len(bad_fp)),
            "q_examples": [
                {
                    "row_id": fc["row_ids"][int(main_idx[i])],
                    "expected": int(q_pred[main_idx[i]]),
                    "got": int(got_q[i]),
                }
                for i in bad_q[:5]
            ],
            "fp_examples": [
                {
                    "row_id": fc["row_ids"][int(main_idx[i])],
                    "expected": int(fp_pred[main_idx[i]]),
                    "got": int(got_fp[i]),
                }
                for i in bad_fp[:5]
            ],
        }

        total_checked += len(main_idx)
        total_bad_q += len(bad_q)
        total_bad_fp += len(bad_fp)

        print(
            "L40S_TASK",
            task,
            f"checked={len(main_idx)}",
            f"q_bad={len(bad_q)}",
            f"fp_bad={len(bad_fp)}",
            flush=True,
        )

        del fc, qc, zeros, got_q, got_fp
        gc.collect()
        torch.cuda.empty_cache()

    result["tasks"] = task_results
    result["total_checked_per_side"] = int(total_checked)
    result["total_q_mismatches"] = int(total_bad_q)
    result["total_fp_mismatches"] = int(total_bad_fp)
    result["peak_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated())

    if total_bad_q != 0 or total_bad_fp != 0:
        raise RuntimeError(
            f"L40S replay mismatch: q={total_bad_q}, fp={total_bad_fp}"
        )

    result["status"] = "PASS"
    result["admission"] = "L40S_ACCEPTED_FOR_P2_SMOKE"
    save_result(out, result)

    print(
        "L40S_ADMISSION_PASS=true",
        f"cell={args.cell_index}",
        f"checked_per_side={total_checked}",
        "q_mismatch=0",
        "fp_mismatch=0",
        flush=True,
    )

except Exception as e:
    result["status"] = "FAIL"
    result["error_type"] = type(e).__name__
    result["error"] = str(e)
    result["traceback"] = traceback.format_exc()
    try:
        if torch.cuda.is_available():
            result["peak_memory_allocated_bytes"] = int(
                torch.cuda.max_memory_allocated()
            )
    except Exception:
        pass
    save_result(out, result)
    print("L40S_ADMISSION_PASS=false", repr(e), flush=True)
    raise

finally:
    for name in ("q", "fp"):
        if name in globals():
            try:
                del globals()[name]
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
