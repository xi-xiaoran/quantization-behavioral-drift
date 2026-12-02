#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, hashlib, json, math, os, sys, traceback
from pathlib import Path

import numpy as np
import torch

ROOT=Path("/path/to/root")
PROJ=ROOT/"workspace"
OV=PROJ/"open_vocab_v1"
MECH=OV/"mechanism_v1"
P2=PROJ/"p2_candidate_interface_v1"

TIE_AMENDMENT=(
    P2/"protocol"/"P2_RESTRICTED_READOUT_TIE_AMENDMENT_v1.json"
)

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
    o1_full_vocab_top1,
    pad_batch,
    projection,
    stratified_limit_indices,
)

RANKS=[]
KS=[2,4,16,128]
METHODS=["zero","endpoint"]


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


def restricted_top1(
    full_logits,
    candidate_ids,
    full_top1=None,
):
    """
    Restriction-consistent exact-tie semantics, amendment v1.

    The primary restricted operator remains the frozen masked
    full-coordinate O1 readout.

    If the SAME-logits full-vocabulary O1 winner is contained in the
    candidate set and is exactly tied for the restricted maximum,
    preserve the full-vocabulary winner.

    Exact float32 equality only; no tolerance.
    """
    if candidate_ids.ndim!=2:
        raise RuntimeError(
            f"candidate_ids must be [B,K], got {tuple(candidate_ids.shape)}"
        )

    if candidate_ids.shape[1] < 2:
        raise RuntimeError("candidate interface must contain >=2 tokens")

    vals=full_logits.gather(1,candidate_ids)

    masked=torch.full_like(
        full_logits,
        float("-inf"),
    )
    masked.scatter_(1,candidate_ids,vals)

    pred=o1_full_vocab_top1(masked)

    if full_top1 is not None:
        full_top1=full_top1.to(
            device=full_logits.device,
            dtype=torch.long,
        )

        member=(
            candidate_ids==full_top1[:,None]
        ).any(dim=1)

        full_val=full_logits.gather(
            1,
            full_top1[:,None],
        ).squeeze(1)

        restricted_max=vals.max(dim=1).values

        # Amendment v1:
        # exact equality in the actual float32 decision tensor.
        preserve=member & (full_val==restricted_max)

        pred=torch.where(
            preserve,
            full_top1,
            pred,
        )

    del vals,masked
    return pred


def run_multik_patch_grid(
    model,
    pipe,
    token_lists,
    candidate128,
    layer,
    patches,
    pad_id,
    method_batch=1,
):
    """
    patches:      [B,M,d] CPU
    candidate128: [B,128] CPU

    Critical invariant:
      one transformer forward for each method batch,
      then K=2/4/16/128/full are all read from THAT SAME logits tensor.
    """
    B,M,_=patches.shape

    if candidate128.shape != (B,128):
        raise RuntimeError(
            f"candidate shape mismatch: {tuple(candidate128.shape)} "
            f"vs {(B,128)}"
        )

    if int(method_batch)!=1:
        raise RuntimeError(
            "P2 smoke freezes causal_method_batch=1 so forward counting "
            "is exactly one method per transformer forward"
        )

    device=next(
        (p.device for p in model.parameters() if p.device.type!="meta"),
        torch.device("cuda:0")
    )

    base_ids,base_mask,base_pos=pad_batch(
        token_lists,
        pad_id,
        device,
    )

    keys=[str(K) for K in KS]+["full"]

    preds={
        k:torch.empty((B,M),dtype=torch.int32)
        for k in keys
    }

    block=pipe.get_transformer_layers(model)[layer]
    forward_count=0

    for j in range(M):
        mb=1

        ids=base_ids
        mask=base_mask
        pos=base_pos

        patch=patches[:,j,:].contiguous()

        ar=torch.arange(B,device=device)

        active_cpu=torch.any(patch!=0,dim=1)
        has_active=bool(active_cpu.any().item())

        if not has_active:
            # Exact old causal zero semantics: NO HOOK.
            with torch.inference_mode():
                out=model(
                    input_ids=ids,
                    attention_mask=mask,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
            forward_count+=1

        else:
            active_local=torch.nonzero(
                active_cpu,
                as_tuple=False
            ).flatten()

            active_ar=active_local.to(
                device=device,
                dtype=torch.long,
            )

            active_patch=patch.index_select(
                0,
                active_local,
            )

            def hook(_module,hook_args,hook_kwargs):
                if hook_args:
                    x=hook_args[0]
                else:
                    x=hook_kwargs["hidden_states"]

                ai=active_ar
                ap=pos.index_select(0,ai)

                cur=x[ai,ap,:]

                # Match frozen patch engine:
                # mutate selected positions in place; never clone residual.
                x[ai,ap,:]=cur+active_patch.to(
                    device=x.device,
                    dtype=x.dtype,
                )
                return None

            h=block.register_forward_pre_hook(
                hook,
                with_kwargs=True,
            )

            try:
                with torch.inference_mode():
                    out=model(
                        input_ids=ids,
                        attention_mask=mask,
                        use_cache=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                forward_count+=1
            finally:
                h.remove()

        logits=out.logits[ar,pos,:].float()

        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite patched logits")

        # Full readout.
        pfull=o1_full_vocab_top1(logits)
        preds["full"][:,j]=(
            pfull.detach().cpu().to(torch.int32)
        )

        # ALL restricted interfaces from SAME logits.
        c128=candidate128.to(
            device=device,
            dtype=torch.long,
        )

        if int(c128.min())<0 or int(c128.max())>=logits.shape[1]:
            raise RuntimeError("candidate token id outside vocabulary")

        for K in KS:
            pk=restricted_top1(
                logits,
                c128[:,:K],
                full_top1=pfull,
            )
            preds[str(K)][:,j]=(
                pk.detach().cpu().to(torch.int32)
            )
            del pk

        del out,logits,pfull,c128,patch
        gc.collect()
        torch.cuda.empty_cache()

    return preds,forward_count


def run_o1_aligned_multik_subset(
    model,
    pipe,
    token_lists,
    candidate128_all,
    global_indices,
    layer,
    patches,
    pad_id,
    source_batch_size=8,
    method_batch=1,
):
    """
    Exact analogue of run_o1_aligned_patch_subset, except every transformer
    forward produces K=2/4/16/128/full readouts from the same logits.
    """
    idx=[int(i) for i in global_indices]

    if patches.ndim!=3:
        raise RuntimeError(
            f"patch tensor must be [S,M,d], got {tuple(patches.shape)}"
        )

    if len(idx)!=int(patches.shape[0]):
        raise RuntimeError("selected-index/patch row mismatch")

    if len(set(idx))!=len(idx):
        raise RuntimeError("selected indices must be unique")

    n=len(token_lists)

    if candidate128_all.shape != (n,128):
        raise RuntimeError(
            f"full candidate artifact shape mismatch "
            f"{tuple(candidate128_all.shape)} vs {(n,128)}"
        )

    bs=int(source_batch_size)
    M=int(patches.shape[1])
    d=int(patches.shape[2])

    blocks={}

    for out_pos,g in enumerate(idx):
        start=(g//bs)*bs
        blocks.setdefault(start,[]).append((out_pos,g))

    keys=[str(K) for K in KS]+["full"]

    result={
        k:torch.full(
            (len(idx),M),
            -1,
            dtype=torch.int32,
        )
        for k in keys
    }

    total_forward_count=0

    for start in sorted(blocks):
        stop=min(n,start+bs)
        full_idx=list(range(start,stop))

        full_patch=torch.zeros(
            (len(full_idx),M,d),
            dtype=patches.dtype,
        )

        for out_pos,g in blocks[start]:
            full_patch[g-start]=patches[out_pos]

        block_candidates=candidate128_all[
            full_idx
        ].contiguous()

        block_pred,nfw=run_multik_patch_grid(
            model,
            pipe,
            [token_lists[i] for i in full_idx],
            block_candidates,
            layer,
            full_patch,
            pad_id,
            method_batch=method_batch,
        )

        total_forward_count+=nfw

        for out_pos,g in blocks[start]:
            local=g-start
            for k in keys:
                result[k][out_pos]=block_pred[k][local]

        del full_patch,block_candidates,block_pred
        gc.collect()
        torch.cuda.empty_cache()

    expected_forwards=len(blocks)*M

    if total_forward_count!=expected_forwards:
        raise RuntimeError(
            f"forward-count invariant failed: got={total_forward_count} "
            f"expected={expected_forwards}"
        )

    return result,total_forward_count,len(blocks)


def load_full_fp_basis(fp_tid):
    root=MECH/"bases"/"full"/fp_tid

    man=json.load(open(root/"manifest.json"))

    if man.get("status")!="PASS":
        raise RuntimeError(
            f"full FP basis not PASS: {fp_tid}"
        )

    return torch.load(
        root/"bases.pt",
        map_location="cpu",
        weights_only=False,
    )


ap=argparse.ArgumentParser()
ap.add_argument("--p2-cell-index",type=int,required=True)
ap.add_argument("--row-batch",type=int,default=8)
ap.add_argument("--method-batch",type=int,default=1)
ap.add_argument("--output-root",type=str,required=True)
args=ap.parse_args()

if not TIE_AMENDMENT.is_file():
    raise RuntimeError(
        f"missing frozen tie amendment: {TIE_AMENDMENT}"
    )

tie_amendment=json.load(open(TIE_AMENDMENT))

if tie_amendment.get("status")!="FROZEN":
    raise RuntimeError("tie amendment is not FROZEN")

rule=tie_amendment.get("amended_rule",{})

if rule.get("name")!="restriction_consistent_exact_tie_v1":
    raise RuntimeError("unexpected tie amendment rule")

if float(rule.get("numeric_tolerance",-1))!=0.0:
    raise RuntimeError("tie amendment tolerance must be exactly zero")

preg=json.load(open(
    P2/"registry/P2_FORMAL_REGISTRY_v1.json"
))
proto=json.load(open(
    P2/"protocol/P2_PROTOCOL_FROZEN_v1.json"
))
hw=json.load(open(
    P2/"protocol/P2_HARDWARE_AMENDMENT_v1.json"
))

if preg["status"]!="FROZEN":
    raise RuntimeError("P2 registry not frozen")
if proto["status"]!="FROZEN":
    raise RuntimeError("P2 protocol not frozen")
if hw["decision"]!="H200_ONLY_FOR_FORMAL_P2":
    raise RuntimeError("P2 H200 amendment mismatch")

cell=preg["cells"][args.p2_cell_index]

qz=cell["quantizer"]
cid=cell["condition_id"]
model_tag=cell["model_tag"]
layer=int(cell["layer"])
fp_tid=cell["fp_target_id"]
q_tid=cell["q_target_id"]
src_idx=int(cell["source_mechanism_cell_index"])

mreg=mechanism_registry()
src=mreg["cells"][src_idx]

for key in [
    "quantizer",
    "condition_id",
    "model_tag",
    "fp_target_id",
    "q_target_id",
]:
    if str(src[key])!=str(cell[key]):
        raise RuntimeError(
            f"P2/source registry mismatch key={key}"
        )

if int(src["layer"])!=layer:
    raise RuntimeError("P2/source layer mismatch")

contract=mechanism_contract()

if int(args.row_batch)!=int(
    contract["execution"]["causal_row_batch"]
):
    raise RuntimeError(
        f"causal row batch drift: {args.row_batch}"
    )

if int(args.method_batch)!=int(
    contract["execution"]["causal_method_batch"]
):
    raise RuntimeError(
        f"causal method batch drift: {args.method_batch}"
    )

if int(args.method_batch)!=1:
    raise RuntimeError(
        "P2 causal formal requires method_batch=1"
    )

outroot=(
    Path(args.output_root)/qz/cid/f"layer_{layer}"
)
mp=outroot/"manifest.json"

manifest={
    "format":"p2_complete_endpoint_reverse_v1",
              "direction":"FP_to_Q",
              "receiver":"FP",
              "sender_endpoint":"Q",
              "primary_metric":"toward_q_rate",
        "restricted_readout_semantics":"restriction_consistent_exact_tie_v1",
        "restricted_readout_tolerance":0.0,
        "tie_amendment_path":str(TIE_AMENDMENT),
        "tie_amendment_sha256":sha256_file(TIE_AMENDMENT),
    "status":"RUNNING",
    "p2_cell_index":args.p2_cell_index,
    "source_mechanism_cell_index":src_idx,
    "quantizer":qz,
    "condition_id":cid,
    "model_tag":model_tag,
    "layer":layer,
    "ranks":RANKS,
    "endpoint_policy":"fold_local_full_uncapped_basis",
    "methods":METHODS,
    "candidate_sizes":[2,4,16,128,"full"],
    "direction":"FP_to_Q",
    "receiver":"FP",
    "sender_endpoint":"Q",
    "reverse_metric":"toward_q_rate",
    "formal_row_policy":
        "all natural flips with no subsampling; plus 5 fold-stratified stable sentinel rows per task for engineering sanity only",
    "patch_definition":
        "projection(Q_state-FP_state, "
        "fold-specific full FP uncapped ordered basis)",
    "forward_semantics":
        "one transformer forward per O1-block x method; "
        "all five K readouts from same logits",
    "worker_sha256":sha256_file(Path(__file__).resolve()),
    "p2_complete_endpoint_spec_sha256":sha256_file(
        Path(
            "/path/to/root/projects/"
            "workspace/"
            "revision_experiments_v1/09_p2_complete_endpoint/"
            "protocol/P2_COMPLETE_ENDPOINT_SPEC_v1.json"
        )
    ),
    "revision_effective_protocol_sha256":sha256_file(
        Path(
            "/path/to/root/projects/"
            "workspace/"
            "revision_experiments_v1/00_protocol/"
            "CURRENT_EFFECTIVE_PROTOCOL.json"
        )
    ),
    "p2_reverse_spec_sha256":sha256_file(
        Path(
            "/path/to/root/projects/"
            "workspace/"
            "revision_experiments_v1/05_p2_reverse/protocol/"
            "P2_REVERSE_SPEC_v1.json"
        )
    ),
    "p2_protocol_sha256":sha256_file(
        P2/"protocol/P2_PROTOCOL_FROZEN_v1.json"
    ),
    "p2_hardware_amendment_sha256":sha256_file(
        P2/"protocol/P2_HARDWARE_AMENDMENT_v1.json"
    ),
    "p2_registry_sha256":sha256_file(
        P2/"registry/P2_FORMAL_REGISTRY_v1.json"
    ),
    "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
}

try:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    gpu=torch.cuda.get_device_name(0)
    manifest["gpu"]=gpu

    if "H200" not in gpu:
        raise RuntimeError(
            f"P2 causal formal requires H200, got {gpu}"
        )

    fp_basis=load_full_fp_basis(fp_tid)

    for f in range(5):
        z=fp_basis["layers"][str(layer)][str(f)]["uncapped"]
        B=z["basis"]

        # Complete endpoint uses the entire fold-local uncapped basis.
        # No common-rank clamp is permitted.
        if int(z["shared_k"]) != int(B.shape[1]):
            raise RuntimeError(
                f"endpoint basis width/shared_k mismatch fold={f}: "
                f"{B.shape[1]} vs {z['shared_k']}"
            )

        if int(B.shape[1]) <= 0:
            raise RuntimeError(
                f"empty endpoint basis fold={f}"
            )

    qreg=get_quant_registry(qz)
    causal,pipe=load_quant_modules(qz)
    target=get_causal_target(
        qreg,
        cid,
        layer,
    )

    fp,q,tok,_me,_co=causal.load_models(
        qreg,
        target,
    )

    # P2 reverse intervention runs on FP only.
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

    torch.cuda.reset_peak_memory_stats()

    task_manifest={}
    total_forwards=0
    total_expected=0

    for task in TASKS:
        fc=load_collection(fp_tid,task)
        qc=load_collection(q_tid,task)

        if fc["row_ids"]!=qc["row_ids"]:
            raise RuntimeError(
                f"FP/Q row mismatch {task}"
            )

        rows=fc["row_ids"]
        folds=aligned_folds(task,rows)

        tc=load_token_cache(model_tag,task)

        if tc["row_ids"]!=rows:
            raise RuntimeError(
                f"token-cache mismatch {task}"
            )

        mask_path=(
            P2/"candidates"/"formal"/"condition_masks"/
            qz/cid/f"{task}.pt"
        )

        cm=torch.load(
            mask_path,
            map_location="cpu",
            weights_only=False,
        )

        if cm["row_ids"]!=rows:
            raise RuntimeError(
                f"candidate row mismatch {task}"
            )

        cand128=cm["candidate_token_ids"].to(
            torch.int64
        )

        fp_pred=fc["behavior"]["pred_token_id"].numpy().astype(
            np.int64
        )
        q_pred=qc["behavior"]["pred_token_id"].numpy().astype(
            np.int64
        )

        # Reconfirm frozen candidate semantics.
        if not torch.equal(
            cand128[:,0],
            torch.from_numpy(fp_pred),
        ):
            raise RuntimeError(
                f"candidate FP-first invariant failed {task}"
            )

        natural=(fp_pred!=q_pred)

        flip_all=np.nonzero(natural)[0].astype(np.int64)
        stable_all=np.nonzero(~natural)[0].astype(np.int64)

        # Formal primary causal population:
        # every natural flip, with NO subsampling.
        #
        # Five stable rows (one per fold) are retained only as an engineering
        # sentinel for zero-patch identity / accidental harm. They are NOT a
        # formal stable-harm estimator and must not enter the primary claim.
        flip_idx=flip_all.copy()

        stable_idx=stratified_limit_indices(
            stable_all,
            folds,
            5,
        )

        if len(stable_idx)!=5:
            raise RuntimeError(
                f"formal stable sentinel selector failed {task}"
            )

        if set(folds[int(i)] for i in stable_idx)!=set(range(5)):
            raise RuntimeError(
                f"formal stable sentinel fold coverage failed {task}"
            )

        main_idx=np.asarray(
            sorted(
                set(flip_idx.tolist()+stable_idx.tolist())
            ),
            dtype=np.int64,
        )

        if len(flip_idx)==0:
            raise RuntimeError(
                f"formal task has zero natural flips {task}"
            )

        fps=fc["states"][layer].float()
        qs=qc["states"][layer].float()

        d=int(fps.shape[1])

        patches=torch.zeros(
            (len(main_idx),len(METHODS),d),
            dtype=torch.float32,
        )

        patch_norms=[]

        for oi,idx in enumerate(main_idx):
            fold=int(folds[int(idx)])

            B=fp_basis[
                "layers"
            ][str(layer)][str(fold)]["uncapped"]["basis"].float()

            delta=(
                qs[int(idx)]-fps[int(idx)]
            ).float()

            # Fold-local complete support endpoint.
            endpoint_rank=int(B.shape[1])

            p=projection(
                delta,
                B,
            ).float()

            patches[oi,1]=p

            row_norms={
                "zero":0.0,
                "endpoint":float(p.norm()),
                "endpoint_rank":endpoint_rank,
            }

            patch_norms.append(row_norms)

        pred,nfw,nblocks=run_o1_aligned_multik_subset(
            fp,
            pipe,
            tc["token_lists"],
            cand128,
            main_idx.tolist(),
            layer,
            patches,
            pad_id,
            source_batch_size=args.row_batch,
            method_batch=args.method_batch,
        )

        expected_fw=nblocks*len(METHODS)

        if nfw!=expected_fw:
            raise RuntimeError(
                f"K multiplied forward count {task}: "
                f"{nfw} vs {expected_fw}"
            )

        total_forwards+=nfw
        total_expected+=expected_fw

        local_fp=fp_pred[main_idx]
        local_q=q_pred[main_idx]

        # HARD ZERO-PATCH GATE:
        # restricted and full readouts must ALL reproduce frozen FP baseline.
        zero_mismatch={}

        for key in ["2","4","16","128","full"]:
            got=pred[key][:,0].numpy().astype(np.int64)
            bad=int((got!=local_fp).sum())
            zero_mismatch[key]=bad

            if bad:
                raise RuntimeError(
                    f"zero baseline mismatch {cid} {task} "
                    f"K={key}: {bad}/{len(main_idx)}"
                )

        # Primary denominator is every frozen natural flip.
        # Five stable rows are engineering sentinels only.
        local_flip=(local_fp!=local_q)
        local_stable=~local_flip

        if int(local_flip.sum())!=len(flip_all):
            raise RuntimeError(
                f"formal natural-flip denominator drift {task}: "
                f"{int(local_flip.sum())} vs {len(flip_all)}"
            )

        if int(local_stable.sum())!=5:
            raise RuntimeError(
                f"formal stable sentinel denominator drift {task}"
            )

        metrics={}

        for key in ["2","4","16","128","full"]:
            metrics[key]={}

            for mi,name in enumerate(METHODS):
                got=pred[key][:,mi].numpy().astype(np.int64)

                toward_q=int(
                    (got[local_flip]==local_q[local_flip]).sum()
                )

                harmed=int(
                    (got[local_stable]!=local_q[local_stable]).sum()
                )

                metrics[key][name]={
                    "flip_n":int(local_flip.sum()),
                    "toward_q":toward_q,
                    "toward_q_rate":
                        toward_q/float(local_flip.sum()),
                    "stable_n":int(local_stable.sum()),
                    "harmed":harmed,
                    "harm_rate":
                        harmed/float(local_stable.sum()),
                }

        pp=outroot/f"{task}.pt"

        save_pt(pp,{
            "format":"p2_causal_multik_formal_predictions_tiev1",
              "restricted_readout_semantics":"restriction_consistent_exact_tie_v1",
              "restricted_readout_tolerance":0.0,
              "tie_amendment_path":str(TIE_AMENDMENT),
              "tie_amendment_sha256":sha256_file(TIE_AMENDMENT),
            "p2_cell_index":args.p2_cell_index,
            "quantizer":qz,
            "condition_id":cid,
            "model_tag":model_tag,
            "task":task,
            "layer":layer,
            "global_indices":torch.tensor(
                main_idx,
                dtype=torch.int64,
            ),
            "row_ids":[rows[int(i)] for i in main_idx],
            "folds":[int(folds[int(i)]) for i in main_idx],
            "methods":METHODS,
            "ranks":RANKS,
    "endpoint_policy":"fold_local_full_uncapped_basis",
            "predictions":pred,
            "fp_full_pred":torch.from_numpy(local_fp).to(torch.int32),
            "q_full_pred":torch.from_numpy(local_q).to(torch.int32),
            "patch_norms":patch_norms,
            "candidate_mask_sha256":sha256_file(mask_path),
            "forward_count":nfw,
            "expected_forward_count":expected_fw,
            "o1_blocks":nblocks,
        })

        task_manifest[task]={
            "rows":len(main_idx),
            "flip_rows":int(local_flip.sum()),
            "stable_rows":int(local_stable.sum()),
            "stable_rows_role":"engineering sentinel only; not a formal stable-harm estimate",
            "formal_primary_rows":"all natural flips",
            "folds":sorted(
                set(int(folds[int(i)]) for i in main_idx)
            ),
            "zero_mismatch":zero_mismatch,
            "o1_blocks":nblocks,
            "forward_count":nfw,
            "expected_forward_count":expected_fw,
            "k_readouts_per_forward":5,
            "metrics":metrics,
            "prediction_path":str(pp),
            "prediction_sha256":sha256_file(pp),
        }

        print(
            "P2_REVERSE_FORMAL_TASK_PASS",
            f"cell={args.p2_cell_index}",
            qz,
            model_tag,
            task,
            f"rows={len(main_idx)}",
            "zero_mismatch=0",
            f"forwards={nfw}",
            f"blocks={nblocks}",
            flush=True,
        )

        del fc,qc,tc,cm,cand128,fps,qs,patches,pred
        gc.collect()
        torch.cuda.empty_cache()

    if total_forwards!=total_expected:
        raise RuntimeError(
            "global forward-count invariant failed"
        )

    manifest["tasks"]=task_manifest
    manifest["total_transformer_forwards"]=total_forwards
    manifest["expected_transformer_forwards"]=total_expected
    manifest["k_readouts_per_forward"]=5
    manifest["peak_memory_allocated_bytes"]=int(
        torch.cuda.max_memory_allocated()
    )
    manifest["status"]="PASS"

    save_json(mp,manifest)

    print(
        "P2_REVERSE_FORMAL_PASS=true",
        f"cell={args.p2_cell_index}",
        f"qz={qz}",
        f"model={model_tag}",
        f"forwards={total_forwards}",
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

    print(
        "P2_CAUSAL_FORMAL_PASS=false",
        repr(e),
        flush=True,
    )
    raise

finally:
    if "q" in globals():
        del q
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
