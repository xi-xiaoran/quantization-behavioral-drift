#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, hashlib, json, math, os, sys, traceback
from pathlib import Path

import torch

ROOT=Path("/path/to/root")
PROJ=ROOT/"workspace"
OV=PROJ/"open_vocab_v1"
MECH=OV/"mechanism_v1"
P2=PROJ/"p2_candidate_interface_v1"

sys.path.insert(0,str(MECH/"src"))

from ov_common import (
    TASKS, SEED, aligned_folds, get_causal_target, get_quant_registry,
    load_quant_modules, load_token_cache, mechanism_contract,
    pad_batch, select_smoke_indices, stable_hash,
)

KS=[2,4,16,128]

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def save_pt(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    torch.save(x,t)
    os.replace(t,p)

def save_json(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(x,indent=2,sort_keys=True)+"\n")
    os.replace(t,p)

ap=argparse.ArgumentParser()
ap.add_argument("--p2-cell-index",type=int,required=True)
ap.add_argument("--mode",choices=["smoke","full"],default="full")
ap.add_argument("--row-batch",type=int,default=4)
args=ap.parse_args()

preg=json.load(open(P2/"registry/P2_FORMAL_REGISTRY_v1.json"))
proto=json.load(open(P2/"protocol/P2_PROTOCOL_FROZEN_v1.json"))

cell=preg["cells"][args.p2_cell_index]
model=cell["model_tag"]
cid=cell["condition_id"]
qz=cell["quantizer"]
layer=int(cell["layer"])

root=P2/"fisher"/args.mode/qz/cid
mp=root/"manifest.json"

manifest={
    "status":"RUNNING",
    "format":"p2_restricted_softmax_fisher_v1",
    "mode":args.mode,
    "p2_cell_index":args.p2_cell_index,
    "quantizer":qz,
    "model_tag":model,
    "condition_id":cid,
    "layer":layer,
    "candidate_sizes":KS,
    "definition":"one categorical MC score-gradient sample per row from FP restricted-softmax over frozen C_K; equal-task uncentered second moment; source-grouped 5-fold cross-fit; Fisher95",
    "transformer_forward_policy":"one FP forward per batch shared by all K",
    "vjp_policy":"four K-specific autograd.grad evaluations on the same forward graph",
    "hardware_policy":"H200_ONLY",
    "worker_sha256":sha256_file(Path(__file__).resolve()),
    "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
}

try:
    contract=mechanism_contract()

    if int(args.row_batch)!=int(contract["execution"]["fisher_row_batch"]):
        raise RuntimeError(
            f"Fisher row batch drift {args.row_batch} vs "
            f"{contract['execution']['fisher_row_batch']}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    gpu=torch.cuda.get_device_name(0)
    manifest["gpu"]=gpu

    if "H200" not in gpu:
        raise RuntimeError(f"P2 formal Fisher requires H200, got {gpu}")

    # FP runtime is unique/frozen and independent of quantizer/calibration.
    src_reg=json.load(open(
        MECH/"registry/OPEN_VOCAB_MECHANISM_REGISTRY_v1.json"
    ))
    meta=next(x for x in src_reg["models"] if x["model_tag"]==model)
    anchor_cid=meta["gptq_anchor_condition_id"]

    qreg=get_quant_registry("gptq")
    causal,pipe=load_quant_modules("gptq")
    target=get_causal_target(qreg,anchor_cid,layer)

    fp,q,tok,_m,_c=causal.load_models(qreg,target)
    del q
    gc.collect()
    torch.cuda.empty_cache()

    fp.eval()
    fp.config.use_cache=False
    fp.requires_grad_(False)

    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError("no pad/eos")
        tok.pad_token=tok.eos_token

    pad_id=int(tok.pad_token_id)
    device=next(p.device for p in fp.parameters() if p.device.type!="meta")
    blocks=pipe.get_transformer_layers(fp)

    score_payload={}
    task_manifest={}

    for task in TASKS:
        mask_path=(
            P2/"candidates"/"formal"/"condition_masks"/qz/cid/f"{task}.pt"
        )
        cm=torch.load(mask_path,map_location="cpu",weights_only=False)

        tc=load_token_cache(model,task)

        if cm["row_ids"]!=tc["row_ids"]:
            raise RuntimeError(f"candidate/token row mismatch {task}")

        folds=aligned_folds(task,tc["row_ids"])
        if args.mode=="smoke":
            sel=select_smoke_indices(
                tc["row_ids"],
                folds,
                int(contract["smoke"]["fisher_rows_per_fold_per_task"])
            )
        else:
            sel=list(range(len(tc["row_ids"])))

        row_ids=[tc["row_ids"][i] for i in sel]
        sfolds=[folds[i] for i in sel]
        token_lists=[tc["token_lists"][i] for i in sel]
        cand_all=cm["candidate_token_ids"][sel].to(torch.long)

        parts={K:[] for K in KS}
        sampled={K:[] for K in KS}

        rb=int(args.row_batch)

        for st in range(0,len(sel),rb):
            en=min(len(sel),st+rb)
            toks=token_lists[st:en]

            ids,mask,pos=pad_batch(toks,pad_id,device)
            B=len(toks)
            ar=torch.arange(B,device=device)

            captures={}
            block=blocks[layer]

            def hook(_module,hargs,hkwargs):
                if hargs:
                    x=hargs[0].detach().requires_grad_(True)
                    captures["x"]=x
                    return (x,)+tuple(hargs[1:]),hkwargs
                kw=dict(hkwargs)
                x=kw["hidden_states"].detach().requires_grad_(True)
                captures["x"]=x
                kw["hidden_states"]=x
                return hargs,kw

            h=block.register_forward_pre_hook(hook,with_kwargs=True)

            try:
                with torch.enable_grad():
                    out=fp(
                        input_ids=ids,
                        attention_mask=mask,
                        use_cache=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )

                    logits=out.logits[ar,pos,:].float()

                    if not torch.isfinite(logits).all():
                        raise RuntimeError(
                            f"non-finite logits {cid} {task} {st}:{en}"
                        )

                    x=captures["x"]
                    ck_batch=cand_all[st:en].to(device)

                    for ki,K in enumerate(KS):
                        ck=ck_batch[:,:K]
                        z=logits.gather(1,ck)
                        probs=torch.softmax(z.detach(),dim=-1)

                        if not torch.isfinite(probs).all():
                            raise RuntimeError(
                                f"non-finite restricted probs K={K}"
                            )

                        local_y=[]

                        # Same immutable row seed convention as Formal A.
                        # Resetting the generator for each K gives each
                        # restricted distribution a deterministic one-sample
                        # categorical Fisher draw without rerunning forward.
                        for bi,rid in enumerate(row_ids[st:en]):
                            g=torch.Generator(device=device)
                            g.manual_seed(
                                stable_hash(f"fisher|{model}|{task}|{rid}")
                            )
                            local_y.append(
                                torch.multinomial(
                                    probs[bi],1,generator=g
                                ).squeeze(0)
                            )

                        local_y=torch.stack(local_y).long()
                        ytok=ck.gather(
                            1,local_y[:,None]
                        ).squeeze(1)

                        logp=torch.log_softmax(z,dim=-1)
                        scalar=logp[ar,local_y].sum()

                        grad=torch.autograd.grad(
                            scalar,
                            x,
                            retain_graph=(ki < len(KS)-1),
                            create_graph=False,
                            allow_unused=False,
                        )[0]

                        gfinal=grad[ar,pos].detach().float()

                        if not torch.isfinite(gfinal).all():
                            raise RuntimeError(
                                f"non-finite Fisher gradient K={K}"
                            )

                        parts[K].append(
                            gfinal.cpu().contiguous()
                        )
                        sampled[K].append(
                            ytok.detach().cpu().to(torch.int32)
                        )

                        del ck,z,probs,local_y,ytok,logp,scalar,grad,gfinal

            finally:
                h.remove()

            del ids,mask,pos,out,logits,x,ck_batch
            gc.collect()
            torch.cuda.empty_cache()

        scores={
            K:torch.cat(parts[K],0).contiguous()
            for K in KS
        }
        samps={
            K:torch.cat(sampled[K],0).contiguous()
            for K in KS
        }

        sp=root/"scores"/f"{task}.pt"

        save_pt(sp,{
            "format":"p2_restricted_fisher_scores_v1",
            "mode":args.mode,
            "p2_cell_index":args.p2_cell_index,
            "quantizer":qz,
            "model_tag":model,
            "condition_id":cid,
            "task":task,
            "row_ids":row_ids,
            "analysis_folds":sfolds,
            "candidate_sizes":KS,
            "sampled_token_id":{str(K):samps[K] for K in KS},
            "scores":{str(K):scores[K] for K in KS},
            "mc_samples_per_row":1,
            "candidate_mask_sha256":sha256_file(mask_path),
        })

        score_payload[task]={
            "row_ids":row_ids,
            "folds":sfolds,
            "scores":scores,
        }

        task_manifest[task]={
            "rows":len(row_ids),
            "scores_path":str(sp),
            "scores_sha256":sha256_file(sp),
        }

        print(
            "P2_RESTRICTED_FISHER_SCORE_PASS",
            f"cell={args.p2_cell_index}",
            qz,model,task,
            f"rows={len(row_ids)}",
            flush=True,
        )

    # K-specific cross-fitted equal-task uncentered Fisher95 bases.
    bases={
        "format":"p2_restricted_fisher_bases_v1",
        "mode":args.mode,
        "p2_cell_index":args.p2_cell_index,
        "quantizer":qz,
        "model_tag":model,
        "condition_id":cid,
        "layer":layer,
        "candidate_sizes":KS,
        "bases":{},
    }

    rank_manifest={}

    for K in KS:
        bases["bases"][str(K)]={}
        rank_manifest[str(K)]={}

        for fold in range(5):
            scaled=[]
            counts={}

            for task in TASKS:
                obj=score_payload[task]
                keep=[
                    i for i,f in enumerate(obj["folds"])
                    if int(f)!=fold
                ]
                x=obj["scores"][K][keep].float().contiguous()
                counts[task]=len(keep)

                if x.shape[0]<10:
                    raise RuntimeError(
                        f"too few Fisher fit rows {task} fold={fold}"
                    )

                scaled.append(
                    x/math.sqrt(float(x.shape[0]))
                )

            pooled=torch.cat(scaled,0).to(
                device=device,
                dtype=torch.float32
            )

            torch.manual_seed(SEED+1900000+K*100+fold)
            torch.cuda.manual_seed_all(SEED+1900000+K*100+fold)

            _u,s,vh=torch.linalg.svd(
                pooled,
                full_matrices=False
            )

            var=s.square()
            total=var.sum()
            cum=torch.cumsum(var,0)/total

            k95=int(torch.searchsorted(
                cum,
                torch.tensor(
                    0.95,
                    device=device,
                    dtype=cum.dtype
                )
            ).item())+1

            k95=max(1,min(k95,vh.shape[0]))

            B=vh[:k95].T.detach().cpu().float().contiguous()

            bases["bases"][str(K)][str(fold)]={
                "basis":B,
                "fisher95_rank":k95,
                "captured_trace_fraction":
                    float(cum[k95-1].detach().cpu()),
                "training_rows_by_task":counts,
            }

            rank_manifest[str(K)][str(fold)]={
                "fisher95_rank":k95,
                "captured_trace_fraction":
                    float(cum[k95-1].detach().cpu()),
            }

            print(
                "P2_RESTRICTED_FISHER_BASIS",
                f"K={K}",
                f"fold={fold}",
                f"rank={k95}",
                flush=True,
            )

            del pooled,_u,s,vh,var,total,cum,B
            gc.collect()
            torch.cuda.empty_cache()

    bp=root/"fisher_bases.pt"
    save_pt(bp,bases)

    manifest["tasks"]=task_manifest
    manifest["ranks"]=rank_manifest
    manifest["basis_path"]=str(bp)
    manifest["basis_sha256"]=sha256_file(bp)
    manifest["status"]="PASS"

    save_json(mp,manifest)

    print(
        "P2_RESTRICTED_FISHER_PASS=true",
        f"cell={args.p2_cell_index}",
        f"qz={qz}",
        f"model={model}",
        flush=True,
    )

except Exception as e:
    manifest["status"]="FAIL"
    manifest["error_type"]=type(e).__name__
    manifest["error"]=str(e)
    manifest["traceback"]=traceback.format_exc()
    save_json(mp,manifest)
    print("P2_RESTRICTED_FISHER_PASS=false",repr(e),flush=True)
    raise

finally:
    if "fp" in globals():
        del fp
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
