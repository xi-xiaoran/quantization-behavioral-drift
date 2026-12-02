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
    get_causal_target,
    get_quant_registry,
    load_collection,
    load_quant_modules,
    load_token_cache,
    mechanism_contract,
    mechanism_registry,
    o1_full_vocab_top1,
    pad_batch,
)

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def save_json(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(x,indent=2,sort_keys=True)+"\n")
    os.replace(t,p)

def save_pt(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    torch.save(x,t)
    os.replace(t,p)

ap=argparse.ArgumentParser()
ap.add_argument("--model-index",type=int,required=True)
args=ap.parse_args()

reg=mechanism_registry()
contract=mechanism_contract()

models=reg["models"]
if args.model_index<0 or args.model_index>=len(models):
    raise RuntimeError(f"bad model-index {args.model_index}")

meta=models[args.model_index]
model_tag=meta["model_tag"]
selected_layers=[int(x) for x in meta["selected_layers"]]
final_layer=selected_layers[-1]
anchor_cid=meta["gptq_anchor_condition_id"]

fp_tids={
    c["fp_target_id"]
    for c in reg["cells"]
    if c["model_tag"]==model_tag
}
if len(fp_tids)!=1:
    raise RuntimeError(f"non-unique FP target for {model_tag}: {fp_tids}")
fp_tid=next(iter(fp_tids))

outroot=P2/"candidates"/"formal"/"fp_top128"/model_tag
mp=outroot/"manifest.json"

manifest={
    "status":"RUNNING",
    "format":"p2_fp_top128_sidecar_manifest_v1",
    "model_index":args.model_index,
    "model_tag":model_tag,
    "fp_target_id":fp_tid,
    "gptq_anchor_condition_id":anchor_cid,
    "selected_layers":selected_layers,
    "final_layer":final_layer,
    "candidate_source":"unpatched FP logits",
    "topk":128,
    "hardware_policy":"H200_ONLY",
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
    manifest["gpu"]=gpu
    if "H200" not in gpu:
        raise RuntimeError(f"formal P2 candidate sidecar requires H200, got {gpu}")

    source_bs=int(contract["execution"]["causal_row_batch"])
    if source_bs!=8:
        raise RuntimeError(f"expected frozen O1 batch size 8, got {source_bs}")

    print(
        "P2_FP_SIDECAR_START",
        f"model={model_tag}",
        f"anchor={anchor_cid}",
        f"gpu={gpu}",
        flush=True,
    )

    qreg=get_quant_registry("gptq")
    causal,pipe=load_quant_modules("gptq")
    target=get_causal_target(qreg,anchor_cid,final_layer)

    torch.cuda.reset_peak_memory_stats()

    fp,q,tok,_m,_c=causal.load_models(qreg,target)
    del q
    gc.collect()
    torch.cuda.empty_cache()

    fp.eval()
    fp.config.use_cache=False

    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError("no pad/eos")
        tok.pad_token=tok.eos_token

    pad_id=int(tok.pad_token_id)
    blocks=pipe.get_transformer_layers(fp)
    device=pipe.embedding_device(fp)

    task_manifest={}

    for task in TASKS:
        fc=load_collection(fp_tid,task)
        tc=load_token_cache(model_tag,task)

        if tc["row_ids"]!=fc["row_ids"]:
            raise RuntimeError(f"token-cache/FP row mismatch {task}")

        rows=fc["row_ids"]
        expected=fc["behavior"]["pred_token_id"].numpy().astype(np.int64)

        ids_parts=[]
        val_parts=[]
        pred_parts=[]

        for st in range(0,len(rows),source_bs):
            en=min(len(rows),st+source_bs)
            toks=tc["token_lists"][st:en]

            ids,mask,pos=pad_batch(toks,pad_id,device)
            B=len(toks)
            ar=torch.arange(B,device=device)

            # Reproduce O1 observer semantics: the formal collection captured
            # the selected-layer final-token states to CPU fp16 during forward.
            captures={}
            handles=[]

            for li in selected_layers:
                def make_hook(layer_index):
                    def hook(_module,hargs,hkwargs):
                        hidden=hargs[0] if hargs else hkwargs["hidden_states"]
                        captures[layer_index]=(
                            hidden[ar,pos,:]
                            .detach()
                            .to("cpu",dtype=torch.float16)
                            .contiguous()
                        )
                        return None
                    return hook

                handles.append(
                    blocks[li].register_forward_pre_hook(
                        make_hook(li),
                        with_kwargs=True,
                    )
                )

            try:
                with torch.inference_mode():
                    out=fp(
                        input_ids=ids,
                        attention_mask=mask,
                        use_cache=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                    logits=out.logits[ar,pos,:].float()

                    full_pred=o1_full_vocab_top1(logits)

                    vals128,top128=torch.topk(
                        logits,
                        k=128,
                        dim=-1,
                    )
            finally:
                for h in handles:
                    h.remove()

            if set(captures)!=set(selected_layers):
                raise RuntimeError(
                    f"O1 capture incomplete {task} {st}:{en}: "
                    f"{sorted(captures)} vs {selected_layers}"
                )

            pred_parts.append(
                full_pred.detach().cpu().to(torch.int32)
            )
            ids_parts.append(
                top128.detach().cpu().to(torch.int32)
            )
            val_parts.append(
                vals128.detach().cpu().float()
            )

            del ids,mask,pos,out,logits,full_pred,vals128,top128,captures
            gc.collect()
            torch.cuda.empty_cache()

        pred=torch.cat(pred_parts,0)
        top128_ids=torch.cat(ids_parts,0)
        top128_logits=torch.cat(val_parts,0)

        expected_t=torch.from_numpy(expected).to(torch.int32)
        bad=np.nonzero(
            pred.numpy().astype(np.int64)!=expected
        )[0]

        if len(bad):
            examples=[
                {
                    "row_id":rows[int(i)],
                    "expected":int(expected[int(i)]),
                    "got":int(pred[int(i)]),
                }
                for i in bad[:10]
            ]
            raise RuntimeError(
                f"FP sidecar exact O1 mismatch {model_tag} {task}: "
                f"{len(bad)}/{len(rows)} examples={examples}"
            )

        # The raw top128 ordering comes directly from torch.topk(k=128).
        # Formal FP top1 is stored separately because exact tie behavior is
        # defined by the frozen O1 k=2 decision operator.
        p=outroot/f"{task}.pt"

        payload={
            "format":"p2_fp_top128_sidecar_v1",
            "model_tag":model_tag,
            "task":task,
            "row_ids":rows,
            "fp_target_id":fp_tid,
            "fp_full_pred":pred,
            "fp_top128_token_ids":top128_ids,
            "fp_top128_logits":top128_logits,
            "top128_operator":"torch.topk(logits.float(),k=128)",
            "full_decision_operator":"frozen O1 torch.topk(logits.float(),k=2).indices[...,0]",
            "source_batch_size":source_bs,
            "hardware":gpu,
        }

        save_pt(p,payload)

        task_manifest[task]={
            "rows":len(rows),
            "full_prediction_mismatches":0,
            "path":str(p),
            "sha256":sha256_file(p),
        }

        print(
            "P2_FP_SIDECAR_TASK_PASS",
            model_tag,
            task,
            f"rows={len(rows)}",
            "full_mismatch=0",
            flush=True,
        )

        del fc,tc,pred,top128_ids,top128_logits,expected_t,payload
        gc.collect()
        torch.cuda.empty_cache()

    manifest["tasks"]=task_manifest
    manifest["peak_memory_allocated_bytes"]=int(
        torch.cuda.max_memory_allocated()
    )
    manifest["status"]="PASS"

    save_json(mp,manifest)

    print(
        "P2_FP_SIDECAR_PASS=true",
        f"model={model_tag}",
        flush=True,
    )

except Exception as e:
    manifest["status"]="FAIL"
    manifest["error_type"]=type(e).__name__
    manifest["error"]=str(e)
    manifest["traceback"]=traceback.format_exc()
    try:
        manifest["peak_memory_allocated_bytes"]=int(
            torch.cuda.max_memory_allocated()
        )
    except Exception:
        pass
    save_json(mp,manifest)
    print("P2_FP_SIDECAR_PASS=false",repr(e),flush=True)
    raise

finally:
    if "fp" in globals():
        del fp
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
