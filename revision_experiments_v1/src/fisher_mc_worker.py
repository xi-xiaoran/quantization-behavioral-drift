#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch


ROOT=Path("/path/to/root")
WS=ROOT/"workspace"
NEW=WS/"revision_experiments_v1"

sys.path.insert(
    0,
    str(WS/"open_vocab_v1/mechanism_v1/src")
)

import ov_common as ov


DRAWS={
    "mc1":"mc1|fisher|{model}|{task}|{row_id}",
    "mc2":"mc2|fisher|{model}|{task}|{row_id}",
}


def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def save_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    os.replace(tmp,p)


def save_torch(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,p)


def overlap(A,B,r):
    r=min(
        int(r),
        int(A.shape[1]),
        int(B.shape[1]),
    )
    if r<=0:
        return None

    qa=torch.linalg.qr(
        A[:,:r].float(),
        mode="reduced",
    ).Q

    qb=torch.linalg.qr(
        B[:,:r].float(),
        mode="reduced",
    ).Q

    return float(
        (
            (qa.T@qb).square().sum()
            / float(r)
        ).item()
    )


def main():

    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--model-index",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--draw",
        choices=["mc1","mc2"],
        required=True,
    )

    ap.add_argument(
        "--mode",
        choices=["smoke","full"],
        required=True,
    )

    ap.add_argument(
        "--row-batch",
        type=int,
        default=4,
    )

    args=ap.parse_args()

    reg=ov.mechanism_registry()
    contract=ov.mechanism_contract()

    if int(args.row_batch) != int(
        contract["execution"]["fisher_row_batch"]
    ):
        raise RuntimeError(
            f"Fisher row-batch drift: "
            f"{args.row_batch}"
        )

    models=reg["models"]

    if not (
        0<=args.model_index<len(models)
    ):
        raise RuntimeError(
            "model-index out of range"
        )

    mm=models[args.model_index]

    model=mm["model_tag"]
    layers=[int(x) for x in mm["selected_layers"]]
    cid=mm["gptq_anchor_condition_id"]

    outroot=(
        NEW/
        "04_fisher_mc_seed/fisher"/
        args.mode/
        args.draw/
        model
    )

    mp=outroot/"manifest.json"

    worker_sha=sha256_file(Path(__file__))

    spec=(
        NEW/
        "04_fisher_mc_seed/protocol/"
        "FISHER_MC_SPEC_v1.json"
    )

    pointer=(
        NEW/
        "00_protocol/"
        "CURRENT_EFFECTIVE_PROTOCOL.json"
    )

    baseline_worker=(
        WS/
        "open_vocab_v1/mechanism_v1/src/"
        "ov_fisher.py"
    )

    reuse_key={
        "worker_sha256":worker_sha,
        "spec_sha256":sha256_file(spec),
        "effective_protocol_sha256":
            sha256_file(pointer),
        "baseline_worker_sha256":
            sha256_file(baseline_worker),
    }

    if mp.is_file():

        old=json.loads(mp.read_text())

        if (
            old.get("status")=="PASS"
            and all(
                old.get(k)==v
                for k,v in reuse_key.items()
            )
        ):
            print(
                "FISHER_MC_REUSE_PASS=true",
                args.mode,
                args.draw,
                model,
            )
            return

        raise RuntimeError(
            f"existing non-reusable artifact: {mp}"
        )

    qreg=ov.get_quant_registry("gptq")
    causal,pipe=ov.load_quant_modules("gptq")

    target=ov.get_causal_target(
        qreg,
        cid,
        layers[-1],
    )

    fp,q,tok,_me,_=causal.load_models(
        qreg,
        target,
    )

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

    device=next(
        p.device
        for p in fp.parameters()
        if p.device.type!="meta"
    )

    blocks=pipe.get_transformer_layers(fp)

    score_payload={}
    task_manifest={}

    try:

        for task in ov.TASKS:

            tc=ov.load_token_cache(
                model,
                task,
            )

            folds=ov.aligned_folds(
                task,
                tc["row_ids"],
            )

            if args.mode=="smoke":

                sel=ov.select_smoke_indices(
                    tc["row_ids"],
                    folds,
                    int(
                        contract["smoke"]
                        ["fisher_rows_per_fold_per_task"]
                    ),
                )

            else:
                sel=list(
                    range(len(tc["row_ids"]))
                )

            token_lists=[
                tc["token_lists"][i]
                for i in sel
            ]

            row_ids=[
                tc["row_ids"][i]
                for i in sel
            ]

            sfolds=[
                folds[i]
                for i in sel
            ]

            parts={
                layer:[]
                for layer in layers
            }

            sampled=[]

            rb=max(
                1,
                int(args.row_batch),
            )

            for st in range(
                0,
                len(sel),
                rb,
            ):

                en=min(
                    len(sel),
                    st+rb,
                )

                toks=token_lists[st:en]

                ids,mask,pos=ov.pad_batch(
                    toks,
                    pad_id,
                    device,
                )

                B=len(toks)

                ar=torch.arange(
                    B,
                    device=device,
                )

                captures={}
                handles=[]

                for li,layer in enumerate(layers):

                    block=blocks[layer]

                    if li==0:

                        def make_first(lid):

                            def hook(
                                _module,
                                hargs,
                                hkwargs,
                            ):

                                if hargs:

                                    x=(
                                        hargs[0]
                                        .detach()
                                        .requires_grad_(True)
                                    )

                                    captures[lid]=x

                                    return (
                                        (x,)
                                        + tuple(hargs[1:]),
                                        hkwargs,
                                    )

                                kw=dict(hkwargs)

                                x=(
                                    kw["hidden_states"]
                                    .detach()
                                    .requires_grad_(True)
                                )

                                captures[lid]=x
                                kw["hidden_states"]=x

                                return hargs,kw

                            return hook

                        h=block.register_forward_pre_hook(
                            make_first(layer),
                            with_kwargs=True,
                        )

                    else:

                        def make_hook(lid):

                            def hook(
                                _module,
                                hargs,
                                hkwargs,
                            ):

                                captures[lid]=(
                                    hargs[0]
                                    if hargs
                                    else hkwargs["hidden_states"]
                                )

                            return hook

                        h=block.register_forward_pre_hook(
                            make_hook(layer),
                            with_kwargs=True,
                        )

                    handles.append(h)

                try:

                    with torch.enable_grad():

                        out=fp(
                            input_ids=ids,
                            attention_mask=mask,
                            use_cache=False,
                            output_hidden_states=False,
                            return_dict=True,
                        )

                        logits=out.logits[
                            ar,
                            pos,
                        ].float()

                        if not torch.isfinite(
                            logits
                        ).all():
                            raise RuntimeError(
                                f"non-finite logits "
                                f"{model} {task} "
                                f"{st}:{en}"
                            )

                        probs=torch.softmax(
                            logits.detach(),
                            dim=-1,
                        )

                        if not torch.isfinite(
                            probs
                        ).all():
                            raise RuntimeError(
                                f"non-finite probs "
                                f"{model} {task} "
                                f"{st}:{en}"
                            )

                        ys=[]

                        for bi,rid in enumerate(
                            row_ids[st:en]
                        ):

                            key=DRAWS[
                                args.draw
                            ].format(
                                model=model,
                                task=task,
                                row_id=rid,
                            )

                            g=torch.Generator(
                                device=device
                            )

                            g.manual_seed(
                                ov.stable_hash(key)
                            )

                            ys.append(
                                torch.multinomial(
                                    probs[bi],
                                    1,
                                    generator=g,
                                ).squeeze(0)
                            )

                        y=torch.stack(
                            ys,
                            0,
                        ).long()

                        logp=torch.log_softmax(
                            logits,
                            dim=-1,
                        )

                        scalar=logp[
                            ar,
                            y,
                        ].sum()

                        xs=[
                            captures[layer]
                            for layer in layers
                        ]

                        gs=torch.autograd.grad(
                            scalar,
                            xs,
                            retain_graph=False,
                            create_graph=False,
                            allow_unused=False,
                        )

                        for layer,grad in zip(
                            layers,
                            gs,
                        ):

                            gfinal=grad[
                                ar,
                                pos,
                            ].detach().float()

                            if not torch.isfinite(
                                gfinal
                            ).all():
                                raise RuntimeError(
                                    f"non-finite Fisher "
                                    f"score {model} "
                                    f"{task} "
                                    f"L{layer} "
                                    f"{st}:{en}"
                                )

                            parts[layer].append(
                                gfinal
                                .cpu()
                                .contiguous()
                            )

                        sampled.append(
                            y.detach()
                            .cpu()
                            .to(torch.int32)
                        )

                finally:

                    for h in handles:
                        h.remove()

                del (
                    ids,
                    mask,
                    pos,
                    out,
                    logits,
                    probs,
                    logp,
                    scalar,
                    xs,
                    gs,
                )

                torch.cuda.empty_cache()

                if (
                    st % max(rb*100,1)==0
                    or en==len(sel)
                ):
                    print(
                        json.dumps({
                            "event":
                                "fisher_mc_score",
                            "mode":args.mode,
                            "draw":args.draw,
                            "model":model,
                            "task":task,
                            "completed":en,
                            "total":len(sel),
                        }),
                        flush=True,
                    )

            scores={
                layer:
                    torch.cat(
                        parts[layer],
                        0,
                    ).contiguous()
                for layer in layers
            }

            samp=torch.cat(
                sampled,
                0,
            )

            sp=(
                outroot/
                "scores"/
                f"{task}.pt"
            )

            save_torch(
                sp,
                {
                    "format":
                        "revision_fisher_mc_scores_v1",
                    "mode":args.mode,
                    "mc_draw":args.draw,
                    "model_tag":model,
                    "task":task,
                    "row_ids":row_ids,
                    "analysis_folds":sfolds,
                    "sampled_token_id":samp,
                    "scores":scores,
                    "mc_samples_per_row":1,
                    "sampling_seed_key":
                        DRAWS[args.draw],
                },
            )

            score_payload[task]={
                "row_ids":row_ids,
                "folds":sfolds,
                "scores":scores,
            }

            task_manifest[task]={
                "rows":len(row_ids),
                "scores_path":str(sp),
                "scores_sha256":
                    sha256_file(sp),
            }

            print(
                "FISHER_MC_SCORE_TASK_PASS=true",
                args.mode,
                args.draw,
                model,
                task,
                len(row_ids),
                flush=True,
            )

        # ----------------------------------------------------
        # Same cross-fitted equal-task Fisher construction
        # as baseline ov_fisher.py.
        # ----------------------------------------------------

        bases={
            "format":
                "revision_empirical_fisher_mc_basis_v1",
            "mode":args.mode,
            "mc_draw":args.draw,
            "model_tag":model,
            "layers":{},
        }

        rank_manifest={}

        baseline_root=(
            ov.MECH/
            "fisher"/
            args.mode/
            model
        )

        baseline_bp=(
            baseline_root/
            "fisher_bases.pt"
        )

        baseline=(
            torch.load(
                baseline_bp,
                map_location="cpu",
                weights_only=False,
            )
            if baseline_bp.is_file()
            else None
        )

        for layer in layers:

            bases["layers"][
                str(layer)
            ]={}

            rank_manifest[
                str(layer)
            ]={}

            for fold in range(5):

                scaled=[]
                counts={}

                for task in ov.TASKS:

                    obj=score_payload[task]

                    keep=[
                        i
                        for i,f in enumerate(
                            obj["folds"]
                        )
                        if int(f)!=fold
                    ]

                    x=(
                        obj["scores"]
                        [layer]
                        [keep]
                        .float()
                        .contiguous()
                    )

                    counts[task]=len(keep)

                    if x.shape[0]<10:
                        raise RuntimeError(
                            f"too few Fisher fit "
                            f"rows {task} "
                            f"fold {fold}"
                        )

                    scaled.append(
                        x/math.sqrt(
                            float(x.shape[0])
                        )
                    )

                pooled=torch.cat(
                    scaled,
                    0,
                ).to(
                    device=device,
                    dtype=torch.float32,
                )

                if not torch.isfinite(
                    pooled
                ).all():
                    raise RuntimeError(
                        f"non-finite pooled "
                        f"{model} "
                        f"L{layer} F{fold}"
                    )

                # EXACT baseline SVD numerical seed.
                torch.manual_seed(
                    ov.SEED
                    + 900000
                    + layer*100
                    + fold
                )

                torch.cuda.manual_seed_all(
                    ov.SEED
                    + 900000
                    + layer*100
                    + fold
                )

                _u,s,vh=torch.linalg.svd(
                    pooled,
                    full_matrices=False,
                )

                if not torch.isfinite(
                    s
                ).all():
                    raise RuntimeError(
                        f"non-finite Fisher "
                        f"singular values "
                        f"{model} "
                        f"L{layer} F{fold}"
                    )

                var=s.square()
                total=var.sum()

                if (
                    not torch.isfinite(total)
                    or float(total)<=0
                ):
                    raise RuntimeError(
                        "non-positive Fisher trace"
                    )

                cum=torch.cumsum(
                    var,
                    0,
                )/total

                k=int(
                    torch.searchsorted(
                        cum,
                        torch.tensor(
                            0.95,
                            device=device,
                            dtype=cum.dtype,
                        ),
                    ).item()
                )+1

                k=max(
                    1,
                    min(
                        k,
                        vh.shape[0],
                    ),
                )

                B=(
                    vh[:k]
                    .T
                    .detach()
                    .cpu()
                    .float()
                    .contiguous()
                )

                entry={
                    "basis":B,
                    "fisher95_rank":k,
                    "captured_trace_fraction":
                        float(
                            cum[k-1]
                            .detach()
                            .cpu()
                        ),
                    "training_rows_by_task":
                        counts,
                }

                rmeta={
                    "fisher95_rank":k,
                    "captured_trace_fraction":
                        entry[
                            "captured_trace_fraction"
                        ],
                }

                if baseline is not None:

                    B0=(
                        baseline["layers"]
                        [str(layer)]
                        [str(fold)]
                        ["basis"]
                        .float()
                    )

                    k0=int(
                        baseline["layers"]
                        [str(layer)]
                        [str(fold)]
                        ["fisher95_rank"]
                    )

                    rmeta[
                        "mc0_fisher95_rank"
                    ]=k0

                    rmeta[
                        "rank_delta_vs_mc0"
                    ]=k-k0

                    rmeta[
                        "top16_overlap_vs_mc0"
                    ]=overlap(
                        B,
                        B0,
                        16,
                    )

                    rmeta[
                        "top32_overlap_vs_mc0"
                    ]=overlap(
                        B,
                        B0,
                        32,
                    )

                bases["layers"][
                    str(layer)
                ][str(fold)]=entry

                rank_manifest[
                    str(layer)
                ][str(fold)]=rmeta

                print(
                    json.dumps({
                        "event":
                            "fisher_mc_basis",
                        "mode":args.mode,
                        "draw":args.draw,
                        "model":model,
                        "layer":layer,
                        "fold":fold,
                        "rank":k,
                        **{
                            k:v
                            for k,v
                            in rmeta.items()
                            if k.startswith(
                                "top"
                            )
                            or k.startswith(
                                "rank_delta"
                            )
                        },
                    }),
                    flush=True,
                )

                del (
                    pooled,
                    _u,
                    s,
                    vh,
                    var,
                    cum,
                    B,
                )

                gc.collect()
                torch.cuda.empty_cache()

        bp=outroot/"fisher_bases.pt"

        save_torch(
            bp,
            bases,
        )

    finally:

        del fp
        gc.collect()
        torch.cuda.empty_cache()

    prov=ov.frozen_provenance_shas()

    manifest={
        "status":"PASS",
        "artifact_type":
            "revision_fisher_mc_seed",
        "mode":args.mode,
        "mc_draw":args.draw,
        "model_index":args.model_index,
        "model_tag":model,
        "selected_layers":layers,
        "definition":
            "Baseline Formal-A Fisher construction "
            "with only categorical MC seed salt changed.",
        "sampling_seed_key":
            DRAWS[args.draw],
        "mc_samples_per_row":1,
        "score_storage_dtype":
            "float32",
        "tasks":task_manifest,
        "ranks":rank_manifest,
        "basis_path":str(bp),
        "basis_sha256":
            sha256_file(bp),
        "baseline_fisher_basis_path":
            str(baseline_bp)
            if baseline_bp.is_file()
            else None,
        "baseline_fisher_basis_sha256":
            sha256_file(baseline_bp)
            if baseline_bp.is_file()
            else None,
        **reuse_key,
        "baseline_mechanism_contract_sha256":
            sha256_file(
                ov.MECH_CONTRACT
            ),
        "baseline_code_manifest_sha256":
            ov.code_manifest_sha(),
        **prov,
        "gpu":
            ov.gpu_name(),
        "slurm_job_id":
            os.environ.get(
                "SLURM_JOB_ID"
            ),
        "slurm_array_task_id":
            os.environ.get(
                "SLURM_ARRAY_TASK_ID"
            ),
    }

    save_json(
        mp,
        manifest,
    )

    print(
        "FISHER_MC_PASS=true",
        args.mode,
        args.draw,
        model,
    )


if __name__=="__main__":
    main()
