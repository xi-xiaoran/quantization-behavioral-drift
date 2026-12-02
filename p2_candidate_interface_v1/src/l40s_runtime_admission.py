#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, hashlib, json, os, sys, traceback
from pathlib import Path

import numpy as np
import torch

ROOT=Path("/path/to/root")
PROJ=ROOT/"workspace"
OV=PROJ/"open_vocab_v1"
MECH=OV/"mechanism_v1"
P2=PROJ/"p2_candidate_interface_v1"

sys.path.insert(0,str(MECH/"src"))

from ov_common import (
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

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def save_json(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp")
    t.write_text(json.dumps(x,indent=2,sort_keys=True)+"\n")
    os.replace(t,p)

ap=argparse.ArgumentParser()
ap.add_argument("--cell-index",type=int,required=True)
ap.add_argument("--side",choices=["q","fp"],required=True)
ap.add_argument("--load-quantizer",choices=["gptq","awq","rtn"],required=True)
args=ap.parse_args()

reg=mechanism_registry()
contract=mechanism_contract()
cell=reg["cells"][args.cell_index]

model_tag=cell["model_tag"]
layer=int(cell["layer"])
model_meta=next(x for x in reg["models"] if x["model_tag"]==model_tag)

if int(cell["depth_index"])!=2:
    raise RuntimeError("admission requires final sampled layer")

if args.side=="q":
    if args.load_quantizer!=cell["quantizer"]:
        raise RuntimeError(
            f"Q side must use original runtime {cell['quantizer']}, "
            f"got {args.load_quantizer}"
        )
    condition_id=cell["condition_id"]
    expected_target=cell["q_target_id"]
else:
    if args.load_quantizer!="gptq":
        raise RuntimeError("FP side must use frozen GPTQ O1 runtime")
    condition_id=model_meta["gptq_anchor_condition_id"]
    expected_target=cell["fp_target_id"]

out=P2/"admission"/"l40s"/cell["quantizer"]/f"cell_{args.cell_index}_{args.side}.json"

res={
    "status":"RUNNING",
    "cell_index":args.cell_index,
    "cell_quantizer":cell["quantizer"],
    "side":args.side,
    "load_quantizer":args.load_quantizer,
    "model_tag":model_tag,
    "condition_id":condition_id,
    "expected_target":expected_target,
    "layer":layer,
    "host":os.uname().nodename,
    "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
    "worker_sha256":sha256_file(Path(__file__).resolve()),
    "torch_version":torch.__version__,
    "torch_cuda_version":torch.version.cuda,
}

try:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    gpu=torch.cuda.get_device_name(0)
    res["gpu"]=gpu

    if "L40S" not in gpu:
        raise RuntimeError(f"expected L40S, got {gpu}")

    print(
        "P2_L40S_RUNTIME_START",
        f"cell={args.cell_index}",
        f"cell_qz={cell['quantizer']}",
        f"side={args.side}",
        f"load_qz={args.load_quantizer}",
        f"model={model_tag}",
        flush=True,
    )

    qreg=get_quant_registry(args.load_quantizer)
    causal,pipe=load_quant_modules(args.load_quantizer)
    target=get_causal_target(qreg,condition_id,layer)

    torch.cuda.reset_peak_memory_stats()

    fp,q,tok,_m,_c=causal.load_models(qreg,target)

    if args.side=="q":
        model=q
        del fp
    else:
        model=fp
        del q

    gc.collect()
    torch.cuda.empty_cache()

    model.eval()
    model.config.use_cache=False

    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError("no pad/eos")
        tok.pad_token=tok.eos_token

    pad_id=int(tok.pad_token_id)

    source_bs=int(contract["execution"]["causal_row_batch"])
    method_bs=int(contract["execution"]["causal_method_batch"])
    mf=int(contract["smoke"]["causal_max_flips_per_task"])
    ms=int(contract["smoke"]["causal_max_stable_per_task"])

    task_results={}
    total_checked=0
    total_bad=0

    for task in TASKS:
        fc=load_collection(cell["fp_target_id"],task)
        qc=load_collection(cell["q_target_id"],task)

        if fc["row_ids"]!=qc["row_ids"]:
            raise RuntimeError(f"FP/Q row mismatch {task}")

        expected_collection=load_collection(expected_target,task)
        if expected_collection["row_ids"]!=fc["row_ids"]:
            raise RuntimeError(f"expected collection row mismatch {task}")

        expected=expected_collection["behavior"]["pred_token_id"].numpy().astype(np.int64)

        fp_pred=fc["behavior"]["pred_token_id"].numpy().astype(np.int64)
        q_pred=qc["behavior"]["pred_token_id"].numpy().astype(np.int64)

        folds=aligned_folds(task,fc["row_ids"])
        flips=np.nonzero(fp_pred!=q_pred)[0].astype(np.int64)
        stable=np.nonzero(fp_pred==q_pred)[0].astype(np.int64)

        fi=stratified_limit_indices(flips,folds,mf)
        si=stratified_limit_indices(stable,folds,ms)

        idx=np.asarray(
            sorted(set(fi.tolist()+si.tolist())),
            dtype=np.int64,
        )

        tc=load_token_cache(model_tag,task)
        if tc["row_ids"]!=fc["row_ids"]:
            raise RuntimeError(f"token-cache mismatch {task}")

        state=expected_collection["states"][layer]
        d=int(state.shape[1])

        zero=torch.zeros(
            (len(idx),1,d),
            dtype=torch.float32,
        )

        got=run_o1_aligned_patch_subset(
            model,
            pipe,
            tc["token_lists"],
            idx.tolist(),
            layer,
            zero,
            pad_id,
            source_batch_size=source_bs,
            method_batch=method_bs,
        )[:,0].numpy().astype(np.int64)

        bad=np.nonzero(got!=expected[idx])[0]

        task_results[task]={
            "checked":int(len(idx)),
            "selected_flips":int(len(fi)),
            "selected_stable":int(len(si)),
            "mismatches":int(len(bad)),
            "examples":[
                {
                    "row_id":fc["row_ids"][int(idx[j])],
                    "expected":int(expected[idx[j]]),
                    "got":int(got[j]),
                }
                for j in bad[:5]
            ],
        }

        print(
            "P2_L40S_RUNTIME_TASK",
            task,
            f"side={args.side}",
            f"checked={len(idx)}",
            f"bad={len(bad)}",
            flush=True,
        )

        total_checked+=len(idx)
        total_bad+=len(bad)

        del fc,qc,expected_collection,tc,zero,got,state
        gc.collect()
        torch.cuda.empty_cache()

    res["tasks"]=task_results
    res["total_checked"]=int(total_checked)
    res["total_mismatches"]=int(total_bad)
    res["peak_memory_allocated_bytes"]=int(torch.cuda.max_memory_allocated())

    if total_bad:
        raise RuntimeError(
            f"L40S exact O1 replay mismatch side={args.side}: {total_bad}"
        )

    res["status"]="PASS"
    save_json(out,res)

    print(
        "P2_L40S_RUNTIME_SIDE_PASS=true",
        f"cell={args.cell_index}",
        f"side={args.side}",
        f"checked={total_checked}",
        "mismatch=0",
        flush=True,
    )

except Exception as e:
    res["status"]="FAIL"
    res["error_type"]=type(e).__name__
    res["error"]=str(e)
    res["traceback"]=traceback.format_exc()
    try:
        res["peak_memory_allocated_bytes"]=int(torch.cuda.max_memory_allocated())
    except Exception:
        pass
    save_json(out,res)
    print("P2_L40S_RUNTIME_SIDE_PASS=false",repr(e),flush=True)
    raise

finally:
    if "model" in globals():
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
