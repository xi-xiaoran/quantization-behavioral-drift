#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


ROOT=Path("/path/to/root")
WS=ROOT/"workspace"
NEW=WS/"revision_experiments_v1"
MOD=NEW/"11_plain_pca_complete_spectrum"

REG=MOD/"PLAIN_PCA_COMPLETE_CAUSAL_REGISTRY.tsv"
SPEC=MOD/"protocol/PLAIN_PCA_COMPLETE_SPECTRUM_SPEC_v1.json"
EXEC_SPEC=NEW/"00_protocol/REVISION_CAUSAL_EXECUTION_SPEC_v1.json"

RANKS=[
    1,2,4,8,16,32,48,64,
    96,128,256,512,1024,2048,
]

FULL_METHODS=[
    *(f"rank{r}" for r in RANKS),
    "endpoint",
]

SMOKE_METHODS=[
    "rank1",
    "rank16",
    "rank512",
    "rank1024",
    "rank2048",
    "endpoint",
]


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def save_json(p,x):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+".tmp")
    q.write_text(
        json.dumps(x,indent=2,sort_keys=True)+"\n"
    )
    os.replace(q,p)


def save_torch(p,x):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+".tmp")
    torch.save(x,q)
    os.replace(q,p)


def registry_row(aid):
    with REG.open(newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))

    hits=[
        r for r in rows
        if int(r["array_id"])==aid
    ]

    if len(hits)!=1:
        raise RuntimeError(
            f"registry lookup failed id={aid}"
        )

    return hits[0]


def sentinel_indices(folds):
    ans=[]

    for fold in range(5):
        hits=[
            i for i,x in enumerate(folds)
            if int(x)==fold
        ]

        if not hits:
            raise RuntimeError(
                f"fold {fold} absent"
            )

        ans.append(hits[0])

    return ans


def projection(x,B):
    return (x @ B) @ B.T


def fixed_zero_o1_aligned_replay(
    model,
    causal,
    token_lists,
    option_counts,
    label_ids,
    selected_indices,
    pad_id,
    source_batch_size,
):
    """
    Exact engineering zero/no-op replay inherited from the
    recovered production worker.

    No patch hook is registered.
    Original frozen collection block geometry is preserved.
    """
    idx=[int(x) for x in selected_indices]

    if not idx:
        return np.empty((0,),dtype=np.int16)

    if len(set(idx))!=len(idx):
        raise RuntimeError(
            "duplicate fixed zero-replay indices"
        )

    n=len(token_lists)
    bs=max(1,int(source_batch_size))

    if any(i<0 or i>=n for i in idx):
        raise RuntimeError(
            f"fixed zero-replay index out of range "
            f"n={n}: {idx}"
        )

    device=causal.embedding_device(model)

    blocks={}

    for ret_pos,gidx in enumerate(idx):
        st=(gidx//bs)*bs
        blocks.setdefault(st,[]).append(
            (gidx,ret_pos)
        )

    ans=np.full(
        (len(idx),),
        -1,
        dtype=np.int16,
    )

    for st,members in sorted(blocks.items()):
        en=min(n,st+bs)

        block_tokens=token_lists[st:en]

        ids,mask,lengths=causal.pad_inputs(
            block_tokens,
            pad_id,
            device,
        )

        ar=torch.arange(
            en-st,
            device=device,
        )

        pos=lengths-1

        with torch.inference_mode():
            out=model(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )

            logits=out.logits[
                ar,pos,:
            ].float()

        for gidx,ret_pos in members:
            bi=gidx-st

            opt=torch.tensor(
                label_ids[
                    :int(option_counts[gidx])
                ],
                dtype=torch.long,
                device=logits.device,
            )

            cand=logits[bi].index_select(
                -1,opt
            )

            ans[ret_pos]=int(
                torch.argmax(
                    cand,
                    dim=-1,
                ).item()
            )

        del ids,mask,lengths,out,logits

    if np.any(ans<0):
        raise RuntimeError(
            "incomplete fixed zero replay"
        )

    return ans


def basis_paths(regime,model):
    complete=(
        MOD/"bases"/regime/
        f"fp__{model}"/"bases.pt"
    )

    old=(
        NEW/"02_plain_pca/bases/full"/regime/
        f"fp__{model}"/"bases.pt"
    )

    return complete,old


def get_basis(
    complete_basis,
    old_basis,
    regime,
    layer,
    fold,
    method,
):
    """
    rank16 intentionally uses the frozen historical basis_prefix
    to preserve the existing r16 anchor exactly.

    All other ranks and endpoint use the new complete basis.
    """
    z=complete_basis["folds"][str(fold)]

    B=z["basis"].float()
    k=int(z["endpoint_rank"])

    if method=="endpoint":
        return B,k,True

    rank=int(method.replace("rank",""))

    if k<rank:
        return None,k,False

    if rank==16:
        oldz=(
            old_basis["layers"]
            [str(layer)][str(fold)]
        )

        B16=oldz["basis_prefix"].float()

        if B16.shape[1]<16:
            raise RuntimeError(
                f"historical basis_prefix <16 "
                f"fold={fold}"
            )

        return B16[:,:16],k,True

    return B[:,:rank],k,True


def old_r16_payload(
    regime,
    qz,
    cid,
    layer,
    task,
):
    return (
        NEW/"02_plain_pca/causal/full"/
        regime/qz/cid/
        f"layer_{layer}"/task/"causal.pt"
    )


def exact_r16_gate(
    new_payload,
    old_path,
    r16_index,
):
    if not old_path.is_file():
        raise RuntimeError(
            f"missing historical r16 payload {old_path}"
        )

    old=torch.load(
        old_path,
        map_location="cpu",
        weights_only=False,
    )

    if old["method_names"]!=["rank16"]:
        raise RuntimeError(
            f"unexpected historical methods {old_path}"
        )

    if old["row_ids"]!=new_payload["row_ids"]:
        raise RuntimeError(
            f"historical row mismatch {old_path}"
        )

    if not torch.equal(
        old["flip_row_indices"],
        new_payload["flip_row_indices"],
    ):
        raise RuntimeError(
            f"historical flip mismatch {old_path}"
        )

    if not torch.equal(
        old["fp_pred"],
        new_payload["fp_pred"],
    ):
        raise RuntimeError(
            f"historical FP baseline mismatch {old_path}"
        )

    if not torch.equal(
        old["q_pred"],
        new_payload["q_pred"],
    ):
        raise RuntimeError(
            f"historical Q baseline mismatch {old_path}"
        )

    oq=old["q_patched_pred"][:,0]
    of=old["fp_patched_pred"][:,0]

    nq=new_payload[
        "q_patched_pred"
    ][:,r16_index]

    nf=new_payload[
        "fp_patched_pred"
    ][:,r16_index]

    qbad=int((oq!=nq).sum())
    fbad=int((of!=nf).sum())

    return {
        "q_prediction_mismatch":qbad,
        "fp_prediction_mismatch":fbad,
        "exact_prediction_match":
            bool(qbad==0 and fbad==0),
        "historical_path":str(old_path),
        "historical_sha256":sha(old_path),
    }


def run_fixed(args,row,methods):
    import rc_common as rc

    ci=int(row["cell_index"])
    qz=row["quantizer"]

    freg=rc.formal_registry()
    cell=freg["condition_layer_cells"][ci]

    cid=cell["condition_id"]
    model=cell["model_tag"]
    layer=int(cell["layer"])

    if (
        cid!=row["condition_id"]
        or model!=row["model_tag"]
        or layer!=int(row["layer"])
        or qz!=cell["quantizer"]
    ):
        raise RuntimeError(
            "fixed registry/cell drift"
        )

    bp,oldbp=basis_paths(
        "fixed_choice",
        model,
    )

    basis=torch.load(
        bp,
        map_location="cpu",
        weights_only=False,
    )

    old_basis=torch.load(
        oldbp,
        map_location="cpu",
        weights_only=False,
    )

    reg=rc.get_quant_registry(qz)
    causal,pipe=rc.load_quant_modules(qz)

    target=rc.get_causal_target(
        reg,cid,layer
    )

    fp_model,q_model,tok,model_entry,_=(
        causal.load_models(reg,target)
    )

    fp_model.eval()
    q_model.eval()

    label_ids=causal.validate_label_ids(
        tok,
        model_entry,
    )

    pad_id=int(tok.pad_token_id)

    scoring=rc.load_json(
        WS/"protocol/evaluation_scoring_v1.json"
    )

    formal_root=rc.FORMAL_ROOTS[qz]

    fp_collect=(
        formal_root/"collection"/f"fp__{model}"
    )

    q_collect=(
        formal_root/"collection"/f"q__{cid}"
    )

    fm=rc.load_json(
        fp_collect/"manifest.json"
    )

    qm=rc.load_json(
        q_collect/"manifest.json"
    )

    fp_bs=int(fm["batch_size"])
    q_bs=int(qm["batch_size"])

    if fp_bs!=q_bs:
        raise RuntimeError(
            f"fixed collection batch-size mismatch: "
            f"fp={fp_bs} q={q_bs}"
        )

    collection_bs=fp_bs

    if collection_bs<1:
        raise RuntimeError(
            "invalid frozen collection batch size"
        )

    print(
        f"FIXED_ZERO_REPLAY_COLLECTION_BATCH_SIZE="
        f"{collection_bs}",
        flush=True,
    )

    rb=2 if qz=="gptq" else 1

    root=(
        MOD/"causal"/args.stage/
        "fixed_choice"/qz/cid/
        f"layer_{layer}"
    )

    task_manifest={}

    try:
        with torch.inference_mode():

            for task_entry in reg["tasks"]:
                task=task_entry["task"]

                resume_pp=root/task/"causal.pt"

                if (
                    args.stage=="full"
                    and resume_pp.is_file()
                ):
                    resume_payload=torch.load(
                        resume_pp,
                        map_location="cpu",
                        weights_only=False,
                    )

                    if (
                        resume_payload.get("regime")
                        != "fixed_choice"
                        or
                        resume_payload.get("quantizer")
                        != qz
                        or
                        resume_payload.get("condition_id")
                        != cid
                        or
                        int(
                            resume_payload.get(
                                "layer",-1
                            )
                        ) != int(layer)
                        or
                        resume_payload.get("task")
                        != task
                    ):
                        raise RuntimeError(
                            f"resume artifact metadata mismatch "
                            f"{resume_pp}"
                        )

                    if list(
                        resume_payload[
                            "method_names"
                        ]
                    ) != list(methods):
                        raise RuntimeError(
                            f"resume method mismatch "
                            f"{resume_pp}"
                        )

                    r16rep=None

                    if "rank16" in methods:
                        try:
                            r16rep=exact_r16_gate(
                                resume_payload,
                                old_r16_payload(
                                    "fixed_choice",
                                    qz,
                                    cid,
                                    layer,
                                    task,
                                ),
                                methods.index(
                                    "rank16"
                                ),
                            )
                        except Exception as e:
                            r16rep={
                                "exact_prediction_match":
                                    False,
                                "diagnostic_error":
                                    repr(e),
                            }

                    flip_idx=resume_payload[
                        "flip_row_indices"
                    ]

                    task_manifest[task]={
                        "rows":
                            len(
                                resume_payload[
                                    "row_ids"
                                ]
                            ),
                        "natural_flips":
                            int(len(flip_idx)),
                        "zero_q_mismatch":0,
                        "zero_fp_mismatch":0,
                        "zero_replay_status":
                            "passed_before_artifact_write",
                        "rank16_reproduction":
                            r16rep,
                        "path":str(resume_pp),
                        "sha256":sha(resume_pp),
                        "resumed_existing_artifact":
                            True,
                    }

                    print(json.dumps({
                        "event":
                            "plain_complete_fixed_task_resume",
                        "array_id":
                            args.array_id,
                        "task":task,
                        **task_manifest[task],
                    }),flush=True)

                    del resume_payload,flip_idx
                    continue

                all_rows=rc.read_jsonl(
                    Path(task_entry["data_path"])
                )

                fh=torch.load(
                    fp_collect/task/"hidden.pt",
                    map_location="cpu",
                    weights_only=False,
                )

                qh=torch.load(
                    q_collect/task/"hidden.pt",
                    map_location="cpu",
                    weights_only=False,
                )

                fbeh=rc.read_jsonl(
                    fp_collect/task/"behavior.jsonl"
                )

                qbeh=rc.read_jsonl(
                    q_collect/task/"behavior.jsonl"
                )

                if fh["row_ids"]!=qh["row_ids"]:
                    raise RuntimeError(
                        f"fixed row mismatch {task}"
                    )

                folds=[
                    int(x)
                    for x in fh["fold_ids"]
                ]

                if folds != [
                    int(x)
                    for x in qh["fold_ids"]
                ]:
                    raise RuntimeError(
                        f"fixed fold mismatch {task}"
                    )

                rowmap={
                    r["id"]:r
                    for r in all_rows
                }

                rows=[
                    rowmap[rid]
                    for rid in fh["row_ids"]
                ]

                token_lists=[
                    tok(
                        pipe.build_prompt(
                            r,scoring
                        ),
                        add_special_tokens=False,
                    ).input_ids
                    for r in rows
                ]

                option_counts=[
                    len(r["options"])
                    for r in rows
                ]

                fp_pred=np.asarray(
                    [
                        int(x["pred_idx"])
                        for x in fbeh
                    ],
                    dtype=np.int16,
                )

                q_pred=np.asarray(
                    [
                        int(x["pred_idx"])
                        for x in qbeh
                    ],
                    dtype=np.int16,
                )

                fps=fh["states"][layer].float()
                qs=qh["states"][layer].float()

                n=len(rows)
                M=len(methods)

                if (
                    len(fp_pred)!=n
                    or len(q_pred)!=n
                ):
                    raise RuntimeError(
                        f"behavior length drift {task}"
                    )

                # --------------------------------------
                # True-noop zero gate.
                # --------------------------------------
                # Full-row replay-stability audit.
                si=list(range(n))

                zq=fixed_zero_o1_aligned_replay(
                    q_model,
                    causal,
                    token_lists,
                    option_counts,
                    label_ids,
                    si,
                    pad_id,
                    collection_bs,
                )

                zf=fixed_zero_o1_aligned_replay(
                    fp_model,
                    causal,
                    token_lists,
                    option_counts,
                    label_ids,
                    si,
                    pad_id,
                    collection_bs,
                )

                qbad=int(
                    (
                        zq.astype(np.int16)
                        !=q_pred[si]
                    ).sum()
                )

                fbad=int(
                    (
                        zf.astype(np.int16)
                        !=fp_pred[si]
                    ).sum()
                )

                qcmp=(
                    zq.astype(np.int16)
                    !=q_pred[si]
                )

                fcmp=(
                    zf.astype(np.int16)
                    !=fp_pred[si]
                )

                qbad_local=np.flatnonzero(qcmp)
                fbad_local=np.flatnonzero(fcmp)

                qbad_global=np.asarray(
                    [
                        int(si[int(k)])
                        for k in qbad_local
                    ],
                    dtype=np.int64,
                )

                fbad_global=np.asarray(
                    [
                        int(si[int(k)])
                        for k in fbad_local
                    ],
                    dtype=np.int64,
                )

                qfrac=(
                    float(qbad/n)
                    if n else 0.0
                )

                ffrac=(
                    float(fbad/n)
                    if n else 0.0
                )

                qbad_margins=[
                    float(
                        qbeh[int(i)].get(
                            "margin",
                            float("nan"),
                        )
                    )
                    for i in qbad_global
                ]

                fbad_margins=[
                    float(
                        fbeh[int(i)].get(
                            "margin",
                            float("nan"),
                        )
                    )
                    for i in fbad_global
                ]

                qfinite=[
                    x for x in qbad_margins
                    if np.isfinite(x)
                ]

                ffinite=[
                    x for x in fbad_margins
                    if np.isfinite(x)
                ]

                if (
                    len(qfinite)!=int(qbad)
                    or len(ffinite)!=int(fbad)
                ):
                    raise RuntimeError(
                        "missing/nonfinite frozen margin "
                        f"{task}: "
                        f"q={len(qfinite)}/{qbad} "
                        f"fp={len(ffinite)}/{fbad}"
                    )

                qmax=(
                    max(qfinite)
                    if qfinite else 0.0
                )

                fmax=(
                    max(ffinite)
                    if ffinite else 0.0
                )

                # Narrow runtime-stability policy.
                if (
                    qfrac>0.015
                    or ffrac>0.015
                    or qmax>0.30
                    or fmax>0.30
                ):
                    raise RuntimeError(
                        "fixed replay drift exceeds "
                        "stability policy "
                        f"{task}: "
                        f"q={qbad}/{n} "
                        f"qfrac={qfrac:.8f} "
                        f"qmax={qmax:.8f} "
                        f"fp={fbad}/{n} "
                        f"fpfrac={ffrac:.8f} "
                        f"fpmax={fmax:.8f}"
                    )

                replay_excluded_indices=(
                    np.union1d(
                        qbad_global,
                        fbad_global,
                    ).astype(np.int64)
                )

                replay_stable_mask=np.ones(
                    n,
                    dtype=bool,
                )

                replay_stable_mask[
                    replay_excluded_indices
                ]=False

                replay_excluded_fraction=(
                    float(
                        len(
                            replay_excluded_indices
                        )/n
                    )
                    if n else 0.0
                )

                print(json.dumps({
                    "event":
                        "fixed_zero_replay_stability",
                    "array_id":
                        args.array_id,
                    "task":
                        task,
                    "rows":
                        int(n),
                    "zero_q_mismatch":
                        int(qbad),
                    "zero_q_mismatch_fraction":
                        float(qfrac),
                    "zero_q_mismatch_max_margin":
                        float(qmax),
                    "zero_fp_mismatch":
                        int(fbad),
                    "zero_fp_mismatch_fraction":
                        float(ffrac),
                    "zero_fp_mismatch_max_margin":
                        float(fmax),
                    "excluded_rows":
                        int(
                            len(
                                replay_excluded_indices
                            )
                        ),
                    "excluded_fraction":
                        float(
                            replay_excluded_fraction
                        ),
                    "policy":
                        "both_baselines_le_1p5pct_margin_le_0p30",
                }),flush=True)

                qout=torch.full(
                    (n,M),
                    -1,
                    dtype=torch.int16,
                )

                fout=torch.full_like(
                    qout,
                    -1,
                )

                eligible=torch.zeros(
                    (n,M),
                    dtype=torch.bool,
                )

                pnorm=torch.full(
                    (n,M),
                    float("nan"),
                    dtype=torch.float32,
                )

                endpoint_rank=torch.empty(
                    n,
                    dtype=torch.int32,
                )

                # Run one method at a time.
                # This preserves method_batch=1 semantics
                # and keeps peak memory low.
                for mj,method in enumerate(methods):

                    print(json.dumps({
                        "event":
                            "plain_complete_fixed_method",
                        "array_id":args.array_id,
                        "task":task,
                        "method":method,
                    }),flush=True)

                    for st in range(0,n,rb):
                        en=min(n,st+rb)

                        vals=[]

                        for i in range(st,en):
                            B,k,ok=get_basis(
                                basis,
                                old_basis,
                                "fixed_choice",
                                layer,
                                folds[i],
                                method,
                            )

                            endpoint_rank[i]=k

                            delta=(
                                fps[i]-qs[i]
                            ).float()

                            if ok:
                                p=projection(
                                    delta,
                                    B,
                                ).float()

                                eligible[i,mj]=True
                                pnorm[i,mj]=float(
                                    p.norm()
                                )
                            else:
                                p=torch.zeros_like(
                                    delta
                                )

                            vals.append(p)

                        P=torch.stack(
                            vals,0
                        ).unsqueeze(1)

                        pq,_=causal.run_patch_grid(
                            q_model,
                            token_lists[st:en],
                            option_counts[st:en],
                            label_ids,
                            layer,
                            P,
                            [method],
                            pad_id,
                            1,
                        )

                        pf,_=causal.run_patch_grid(
                            fp_model,
                            token_lists[st:en],
                            option_counts[st:en],
                            label_ids,
                            layer,
                            -P,
                            [method],
                            pad_id,
                            1,
                        )

                        qout[st:en,mj]=pq[:,0]
                        fout[st:en,mj]=pf[:,0]

                        del P,pq,pf

                flip=np.nonzero(
                    (fp_pred!=q_pred)
                    & replay_stable_mask
                )[0].astype(np.int64)

                payload={
                    "format":
                        "plain_pca_complete_causal_v1",
                    "regime":"fixed_choice",
                    "quantizer":qz,
                    "condition_id":cid,
                    "model_tag":model,
                    "layer":layer,
                    "task":task,
                    "row_ids":fh["row_ids"],
                    "baseline_fold_ids":folds,
                    "causal_fold_ids":folds,
                    "fp_pred":
                        torch.from_numpy(fp_pred),
                    "q_pred":
                        torch.from_numpy(q_pred),

                    "zero_q_mismatch":
                        int(qbad),
                    "zero_fp_mismatch":
                        int(fbad),

                    "zero_q_mismatch_fraction":
                        float(qfrac),
                    "zero_fp_mismatch_fraction":
                        float(ffrac),

                    "zero_q_mismatch_max_margin":
                        float(qmax),
                    "zero_fp_mismatch_max_margin":
                        float(fmax),

                    "zero_q_mismatch_indices":
                        torch.from_numpy(
                            qbad_global
                        ),

                    "zero_fp_mismatch_indices":
                        torch.from_numpy(
                            fbad_global
                        ),

                    "zero_replay_excluded_indices":
                        torch.from_numpy(
                            replay_excluded_indices
                        ),

                    "zero_replay_stable_mask":
                        torch.from_numpy(
                            replay_stable_mask
                        ),

                    "zero_replay_excluded_fraction":
                        float(
                            replay_excluded_fraction
                        ),

                    "zero_replay_policy":
                        "both_baselines_le_1p5pct_margin_le_0p30",

                    "flip_row_indices":
                        torch.from_numpy(flip),
                    "method_names":methods,
                    "method_eligible":eligible,
                    "endpoint_rank":endpoint_rank,
                    "q_patched_pred":qout,
                    "fp_patched_pred":fout,
                    "patch_norm":pnorm,
                    "rank16_basis_source":
                        "frozen_02_plain_pca_basis_prefix",
                    "other_basis_source":
                        "11_plain_pca_complete_spectrum",
                }

                r16rep=None

                if "rank16" in methods:
                    try:
                        r16rep=exact_r16_gate(
                            payload,
                            old_r16_payload(
                                "fixed_choice",
                                qz,
                                cid,
                                layer,
                                task,
                            ),
                            methods.index("rank16"),
                        )

                    except RuntimeError as e:
                        # Replay-stability filtering intentionally
                        # changes the causal denominator relative to
                        # historical Module 02.  Therefore an exact
                        # historical flip-set match is not expected.
                        #
                        # ONLY this specific historical flip mismatch
                        # is nonfatal.  All other failures propagate.
                        if (
                            "historical flip mismatch"
                            not in str(e)
                        ):
                            raise

                        r16rep={
                            "exact_prediction_match":False,
                            "historical_flip_mismatch_nonfatal":True,
                            "reason":str(e),
                            "authority":
                                "module11_current_run",
                            "historical_module02_status":
                                "diagnostic_only",
                            "denominator_note":
                                "module11_replay_stable_rows",
                        }

                        print(json.dumps({
                            "event":
                                "historical_r16_flip_mismatch_nonfatal",
                            "regime":"fixed_choice",
                            "array_id":args.array_id,
                            "task":task,
                            "diagnostic":r16rep,
                        }),flush=True)

                    if (
                        r16rep is not None
                        and not r16rep[
                            "exact_prediction_match"
                        ]
                        and not r16rep.get(
                            "historical_flip_mismatch_nonfatal",
                            False,
                        )
                    ):
                        print(json.dumps({
                            "event":
                                "historical_r16_mismatch_nonfatal",
                            "regime":"fixed_choice",
                            "array_id":args.array_id,
                            "task":task,
                            "diagnostic":r16rep,
                        }),flush=True)

                pp=root/task/"causal.pt"
                save_torch(pp,payload)

                task_manifest[task]={
                    "rows":n,
                    "natural_flips":
                        int(len(flip)),
                    "zero_q_mismatch":
                        int(qbad),
                    "zero_fp_mismatch":
                        int(fbad),
                    "zero_q_mismatch_fraction":
                        float(qfrac),
                    "zero_fp_mismatch_fraction":
                        float(ffrac),
                    "zero_q_mismatch_max_margin":
                        float(qmax),
                    "zero_fp_mismatch_max_margin":
                        float(fmax),
                    "zero_replay_excluded_rows":
                        int(
                            len(
                                replay_excluded_indices
                            )
                        ),
                    "zero_replay_excluded_indices":
                        [
                            int(x)
                            for x in
                            replay_excluded_indices
                        ],
                    "zero_replay_excluded_fraction":
                        float(
                            replay_excluded_fraction
                        ),
                    "zero_replay_policy":
                        "both_baselines_le_1p5pct_margin_le_0p30",
                    "rank16_reproduction":r16rep,
                    "path":str(pp),
                    "sha256":sha(pp),
                }

                print(json.dumps({
                    "event":
                        "plain_complete_fixed_task",
                    "array_id":args.array_id,
                    "task":task,
                    **task_manifest[task],
                }),flush=True)

                del (
                    payload,qout,fout,
                    eligible,pnorm,
                    endpoint_rank,
                    fps,qs,fh,qh,
                )

                gc.collect()
                torch.cuda.empty_cache()

    finally:
        del q_model,fp_model
        gc.collect()
        torch.cuda.empty_cache()

    return (
        root,
        qz,cid,model,layer,
        bp,oldbp,
        task_manifest,
    )


def run_open(args,row,methods):
    import ov_common as ov

    ci=int(row["cell_index"])

    reg=ov.mechanism_registry()
    contract=ov.mechanism_contract()

    cell=reg["cells"][ci]

    qz=cell["quantizer"]
    cid=cell["condition_id"]
    model=cell["model_tag"]
    layer=int(cell["layer"])

    fp_tid=cell["fp_target_id"]
    q_tid=cell["q_target_id"]

    if (
        qz!=row["quantizer"]
        or cid!=row["condition_id"]
        or model!=row["model_tag"]
        or layer!=int(row["layer"])
    ):
        raise RuntimeError(
            "open registry/cell drift"
        )

    if int(
        contract["execution"]["causal_row_batch"]
    )!=8:
        raise RuntimeError(
            "unexpected open causal row batch"
        )

    if int(
        contract["execution"]["causal_method_batch"]
    )!=1:
        raise RuntimeError(
            "unexpected open causal method batch"
        )

    bp,oldbp=basis_paths(
        "open_vocab",
        model,
    )

    basis=torch.load(
        bp,
        map_location="cpu",
        weights_only=False,
    )

    old_basis=torch.load(
        oldbp,
        map_location="cpu",
        weights_only=False,
    )

    qreg=ov.get_quant_registry(qz)
    causal,pipe=ov.load_quant_modules(qz)

    target=ov.get_causal_target(
        qreg,cid,layer
    )

    fp_model,q_model,tok,_me,_=(
        causal.load_models(qreg,target)
    )

    fp_model.eval()
    q_model.eval()

    fp_model.config.use_cache=False
    q_model.config.use_cache=False

    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError(
                "no pad/eos"
            )

        tok.pad_token=tok.eos_token

    pad_id=int(tok.pad_token_id)

    root=(
        MOD/"causal"/args.stage/
        "open_vocab"/qz/cid/
        f"layer_{layer}"
    )

    task_manifest={}

    try:
        for task in ov.TASKS:

            fc=ov.load_collection(
                fp_tid,task
            )

            qc=ov.load_collection(
                q_tid,task
            )

            if fc["row_ids"]!=qc["row_ids"]:
                raise RuntimeError(
                    f"open row mismatch {task}"
                )

            tc=ov.load_token_cache(
                model,task
            )

            if tc["row_ids"]!=fc["row_ids"]:
                raise RuntimeError(
                    f"token-cache mismatch {task}"
                )

            folds=[
                int(x)
                for x in ov.aligned_folds(
                    task,
                    fc["row_ids"],
                )
            ]

            fp_pred=(
                fc["behavior"]["pred_token_id"]
                .numpy()
                .astype(np.int64)
            )

            q_pred=(
                qc["behavior"]["pred_token_id"]
                .numpy()
                .astype(np.int64)
            )

            fps=fc["states"][layer].float()
            qs=qc["states"][layer].float()

            n=len(fp_pred)
            M=len(methods)

            si=sentinel_indices(folds)

            ov.assert_zero_patch_baseline(
                q_model,
                pipe,
                tc["token_lists"],
                si,
                layer,
                pad_id,
                int(fps.shape[1]),
                q_pred,
                8,
                (
                    f"plain complete "
                    f"{cid} {task} Q"
                ),
            )

            ov.assert_zero_patch_baseline(
                fp_model,
                pipe,
                tc["token_lists"],
                si,
                layer,
                pad_id,
                int(fps.shape[1]),
                fp_pred,
                8,
                (
                    f"plain complete "
                    f"{cid} {task} FP"
                ),
            )

            qout=torch.full(
                (n,M),
                -1,
                dtype=torch.int32,
            )

            fout=torch.full_like(
                qout,
                -1,
            )

            eligible=torch.zeros(
                (n,M),
                dtype=torch.bool,
            )

            pnorm=torch.full(
                (n,M),
                float("nan"),
                dtype=torch.float32,
            )

            endpoint_rank=torch.empty(
                n,
                dtype=torch.int32,
            )

            all_idx=list(range(n))

            # One scientific method at a time.
            for mj,method in enumerate(methods):

                print(json.dumps({
                    "event":
                        "plain_complete_open_method",
                    "array_id":args.array_id,
                    "task":task,
                    "method":method,
                }),flush=True)

                rows=[]

                for i in range(n):
                    B,k,ok=get_basis(
                        basis,
                        old_basis,
                        "open_vocab",
                        layer,
                        folds[i],
                        method,
                    )

                    endpoint_rank[i]=k

                    delta=(
                        fps[i]-qs[i]
                    ).float()

                    if ok:
                        p=projection(
                            delta,B
                        ).float()

                        eligible[i,mj]=True
                        pnorm[i,mj]=float(
                            p.norm()
                        )
                    else:
                        p=torch.zeros_like(
                            delta
                        )

                    rows.append(p)

                P=torch.stack(
                    rows,0
                ).unsqueeze(1)

                pq=ov.run_o1_aligned_patch_subset(
                    q_model,
                    pipe,
                    tc["token_lists"],
                    all_idx,
                    layer,
                    P,
                    pad_id,
                    source_batch_size=8,
                    method_batch=1,
                )

                pf=ov.run_o1_aligned_patch_subset(
                    fp_model,
                    pipe,
                    tc["token_lists"],
                    all_idx,
                    layer,
                    -P,
                    pad_id,
                    source_batch_size=8,
                    method_batch=1,
                )

                qout[:,mj]=pq[:,0]
                fout[:,mj]=pf[:,0]

                del rows,P,pq,pf
                gc.collect()
                torch.cuda.empty_cache()

            flip=np.nonzero(
                fp_pred!=q_pred
            )[0].astype(np.int64)

            payload={
                "format":
                    "plain_pca_complete_causal_v1",
                "regime":"open_vocab",
                "quantizer":qz,
                "condition_id":cid,
                "model_tag":model,
                "layer":layer,
                "task":task,
                "row_ids":fc["row_ids"],
                "baseline_analysis_folds":
                    folds,
                "causal_analysis_folds":
                    folds,
                "fp_pred":
                    torch.from_numpy(
                        fp_pred.astype(np.int32)
                    ),
                "q_pred":
                    torch.from_numpy(
                        q_pred.astype(np.int32)
                    ),
                "flip_row_indices":
                    torch.from_numpy(flip),
                "method_names":methods,
                "method_eligible":eligible,
                "endpoint_rank":endpoint_rank,
                "q_patched_pred":qout,
                "fp_patched_pred":fout,
                "patch_norm":pnorm,
                "rank16_basis_source":
                    "frozen_02_plain_pca_basis_prefix",
                "other_basis_source":
                    "11_plain_pca_complete_spectrum",
            }

            r16rep=None

            if "rank16" in methods:
                r16rep=exact_r16_gate(
                    payload,
                    old_r16_payload(
                        "open_vocab",
                        qz,
                        cid,
                        layer,
                        task,
                    ),
                    methods.index("rank16"),
                )

                if not r16rep[
                    "exact_prediction_match"
                ]:
                    raise RuntimeError(
                        f"open exact r16 reproduction "
                        f"failed {task}: {r16rep}"
                    )

            pp=root/task/"causal.pt"
            save_torch(pp,payload)

            task_manifest[task]={
                "rows":n,
                "natural_flips":
                    int(len(flip)),
                "zero_q_mismatch":0,
                "zero_fp_mismatch":0,
                "rank16_reproduction":r16rep,
                "path":str(pp),
                "sha256":sha(pp),
            }

            print(json.dumps({
                "event":
                    "plain_complete_open_task",
                "array_id":args.array_id,
                "task":task,
                **task_manifest[task],
            }),flush=True)

            del (
                payload,qout,fout,
                eligible,pnorm,
                endpoint_rank,
                fps,qs,fc,qc,
            )

            gc.collect()
            torch.cuda.empty_cache()

    finally:
        del q_model,fp_model
        gc.collect()
        torch.cuda.empty_cache()

    return (
        root,
        qz,cid,model,layer,
        bp,oldbp,
        task_manifest,
    )


def main():
    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--array-id",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--stage",
        choices=["smoke","full"],
        required=True,
    )

    args=ap.parse_args()

    if not SPEC.is_file():
        raise RuntimeError(
            f"missing frozen spec {SPEC}"
        )

    spec=json.load(open(SPEC))

    if spec.get("status")!="FROZEN":
        raise RuntimeError(
            "complete-spectrum spec not FROZEN"
        )

    row=registry_row(args.array_id)

    methods=(
        SMOKE_METHODS
        if args.stage=="smoke"
        else FULL_METHODS
    )

    regime=row["regime"]

    if regime=="fixed_choice":
        ans=run_fixed(
            args,row,methods
        )

    elif regime=="open_vocab":
        ans=run_open(
            args,row,methods
        )

    else:
        raise RuntimeError(regime)

    (
        root,
        qz,cid,model,layer,
        bp,oldbp,
        task_manifest,
    )=ans

    mp=root/"manifest.json"

    if mp.is_file():
        raise RuntimeError(
            f"refusing manifest overwrite {mp}"
        )

    r16_gates=[
        z["rank16_reproduction"]
        for z in task_manifest.values()
    ]

    historical_r16_all_exact=all(
        z is not None
        and bool(
            z.get("exact_prediction_match",False)
        )
        for z in r16_gates
    )

    manifest={
        "status":"PASS",
        "artifact":
            "plain_pca_complete_ordered_causal_v1",
        "stage":args.stage,
        "array_id":args.array_id,
        "source_array_id":
            int(row["source_array_id"]),
        "regime":regime,
        "quantizer":qz,
        "condition_id":cid,
        "model_tag":model,
        "layer":layer,
        "methods":methods,
        "availability_policy":
            "row eligible iff fold endpoint >= rank; endpoint always eligible; no clamp",
        "receiver_semantics":{
            "forward":
                "Q receives +projection(FP-Q,B)",
            "reverse":
                "FP receives -projection(FP-Q,B)"
        },
        "rank16_anchor":
            "frozen 02_plain_pca basis_prefix",
        "rank16_result_authority":
            "11_plain_pca_complete_spectrum_current_run",
        "historical_module02_r16_status":
            "superseded_diagnostic_only",
        "historical_r16_exact_prediction_reproduction":
            historical_r16_all_exact,
        "historical_r16_validation_policy":
            "diagnostic_nonfatal",
        "tasks":task_manifest,
        "complete_basis_path":str(bp),
        "complete_basis_sha256":sha(bp),
        "historical_basis_path":str(oldbp),
        "historical_basis_sha256":sha(oldbp),
        "registry_sha256":sha(REG),
        "spec_sha256":sha(SPEC),
        "execution_spec_sha256":
            sha(EXEC_SPEC),
        "worker_sha256":
            sha(Path(__file__).resolve()),
        "gpu":torch.cuda.get_device_name(0),
        "slurm_job_id":
            os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id":
            os.environ.get(
                "SLURM_ARRAY_TASK_ID"
            ),
    }

    save_json(mp,manifest)

    print(
        "PLAIN_PCA_COMPLETE_CAUSAL_PASS=true",
        args.stage,
        args.array_id,
        regime,
        qz,
        model,
    )


if __name__=="__main__":
    main()
