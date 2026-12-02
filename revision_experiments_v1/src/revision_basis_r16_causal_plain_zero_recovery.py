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

EXEC_SPEC=NEW/"00_protocol/REVISION_CAUSAL_EXECUTION_SPEC_v1.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_jsonl(p):
    out=[]
    with open(p) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def save_json(p,x):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+".tmp")
    q.write_text(json.dumps(x,indent=2)+"\n")
    os.replace(q,p)


def save_torch(p,x):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+".tmp")
    torch.save(x,q)
    os.replace(q,p)


def registry_row(path,array_id):
    with open(path,newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    hits=[r for r in rows if int(r["array_id"])==array_id]
    if len(hits)!=1:
        raise RuntimeError(f"registry lookup failed {path} id={array_id}")
    return hits[0]


def input_fingerprint(x):
    return hashlib.sha256(
        json.dumps(x,sort_keys=True,separators=(",",":")).encode()
    ).hexdigest()


def sentinel_indices(folds):
    out=[]
    for f in range(5):
        hits=[i for i,x in enumerate(folds) if int(x)==f]
        if not hits:
            raise RuntimeError(f"fold {f} absent")
        out.append(hits[0])
    return out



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
    """Replay selected fixed-choice rows in their original collection blocks.

    This is an engineering zero-patch identity check only.

    Important semantics:
      * reconstruct the original contiguous collection batch block;
      * preserve companion rows and padding geometry;
      * register NO hook at all (true zero/no-op);
      * use the same fixed-choice candidate argmax operator as run_patch_grid;
      * return only predictions for selected rows, in caller order.
    """
    idx=[int(x) for x in selected_indices]

    if not idx:
        return np.empty((0,),dtype=np.int16)

    if len(set(idx))!=len(idx):
        raise RuntimeError("duplicate fixed zero-replay indices")

    n=len(token_lists)
    bs=max(1,int(source_batch_size))

    if any(i<0 or i>=n for i in idx):
        raise RuntimeError(
            f"fixed zero-replay index out of range n={n}: {idx}"
        )

    device=causal.embedding_device(model)

    # Map original collection block -> requested rows.
    blocks={}
    for ret_pos,gidx in enumerate(idx):
        st=(gidx//bs)*bs
        blocks.setdefault(st,[]).append((gidx,ret_pos))

    ans=np.full((len(idx),),-1,dtype=np.int16)

    for st,members in sorted(blocks.items()):
        en=min(n,st+bs)

        block_tokens=token_lists[st:en]

        ids,mask,lengths=causal.pad_inputs(
            block_tokens,
            pad_id,
            device,
        )

        ar=torch.arange(en-st,device=device)
        pos=lengths-1

        # CRITICAL: true no-op. No hook is registered.
        with torch.inference_mode():
            out=model(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )

            logits=out.logits[ar,pos,:].float()

        for gidx,ret_pos in members:
            bi=gidx-st

            opt=torch.tensor(
                label_ids[:int(option_counts[gidx])],
                dtype=torch.long,
                device=logits.device,
            )

            cand=logits[bi].index_select(-1,opt)
            pr=int(torch.argmax(cand,dim=-1).item())

            ans[ret_pos]=pr

        del ids,mask,lengths,out,logits

    if np.any(ans<0):
        raise RuntimeError(
            f"incomplete fixed zero replay: {ans.tolist()}"
        )

    return ans


def alt_fold_path(regime,seed,task):
    return (
        NEW/"01_p5_alt_folds/folds"/regime/
        f"seed_{seed}"/f"{task}.jsonl"
    )


def load_alt_folds(regime,seed,task,row_ids):
    p=alt_fold_path(regime,seed,task)
    rows=read_jsonl(p)

    key="fold" if regime=="fixed_choice" else "analysis_fold"

    if len(rows)!=len(row_ids):
        raise RuntimeError(
            f"alt-fold row count mismatch {regime} {task}: "
            f"{len(rows)} vs {len(row_ids)}"
        )

    idkey=None
    for k in ("row_id","id"):
        if rows and all(k in r for r in rows):
            idkey=k
            break

    if idkey is not None:
        mp={str(r[idkey]):int(r[key]) for r in rows}
        if len(mp)!=len(rows):
            raise RuntimeError(f"duplicate alt-fold row IDs {task}")
        try:
            folds=[mp[str(rid)] for rid in row_ids]
        except KeyError as e:
            raise RuntimeError(
                f"alt-fold ID alignment failure {task}: {e}"
            )
        mode=f"id_map:{idkey}"
    else:
        folds=[int(r[key]) for r in rows]
        mode="ordered_file_alignment"

    if any(f not in range(5) for f in folds):
        raise RuntimeError(f"invalid folds {regime} {task}")

    return folds,p,sha(p),mode


def resolve(module,array_id):
    if module=="p5":
        rp=NEW/"01_p5_alt_folds/P5_CAUSAL_FORMAL_REGISTRY.tsv"
    else:
        rp=NEW/"02_plain_pca/PLAIN_PCA_CAUSAL_FORMAL_REGISTRY.tsv"

    row=registry_row(rp,array_id)

    return row,rp


def basis_path(module,regime,seed,model):
    if module=="p5":
        return (
            NEW/"01_p5_alt_folds/bases/full"/regime/
            f"seed_{seed}"/f"fp__{model}"/"bases.pt"
        )

    return (
        NEW/"02_plain_pca/bases/full"/regime/
        f"fp__{model}"/"bases.pt"
    )


def basis16(module,regime,basis,layer,fold):
    z=basis["layers"][str(layer)][str(fold)]

    if module=="p5":
        if regime=="fixed_choice":
            B=z["basis"].float()
        else:
            B=z["uncapped"]["basis"].float()
    else:
        B=z["basis_prefix"].float()

    if B.shape[1] < 16:
        raise RuntimeError(
            f"basis rank <16 module={module} regime={regime} "
            f"layer={layer} fold={fold} rank={B.shape[1]}"
        )

    return B[:,:16]


def output_root(module,regime,seed,qz,cid,layer):
    if module=="p5":
        return (
            NEW/"01_p5_alt_folds/causal/full"/regime/
            f"seed_{seed}"/qz/cid/f"layer_{layer}"
        )

    return (
        NEW/"02_plain_pca/causal/full"/regime/
        qz/cid/f"layer_{layer}"
    )


def run_fixed(args,row,rp):
    import rc_common as rc

    ci=int(row["cell_index"])
    seed=int(row["seed"])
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
        raise RuntimeError("fixed registry/cell drift")

    bp=basis_path(args.module,"fixed_choice",seed,model)
    basis=torch.load(bp,map_location="cpu",weights_only=False)

    qreg=rc.get_quant_registry(qz)
    task_names=[x["task"] for x in qreg["tasks"]]

    fmap_meta={}
    if args.module=="p5":
        for task in task_names:
            p=alt_fold_path("fixed_choice",seed,task)
            fmap_meta[task]={"path":str(p),"sha256":sha(p)}

    prov={
        "module":args.module,
        "regime":"fixed_choice",
        "seed":seed,
        "basis_path":str(bp),
        "basis_sha256":sha(bp),
        "fold_maps":fmap_meta,
        "worker_sha256":sha(Path(__file__).resolve()),
        "execution_spec_sha256":sha(EXEC_SPEC),
        "registry_sha256":sha(rp),
    }
    fp=input_fingerprint(prov)

    out=output_root(
        args.module,"fixed_choice",seed,qz,cid,layer
    )
    mp=out/"manifest.json"

    if mp.is_file():
        old=json.load(open(mp))
        if old.get("status")=="PASS" and old.get("input_fingerprint")==fp:
            print(
                "REVISION_BASIS_CAUSAL_REUSE_PASS=true",
                args.module,"fixed_choice",array_id,
            )
            return
        raise RuntimeError(f"existing non-reusable artifact {mp}")

    if args.preflight:
        print(json.dumps({
            "status":"PREFLIGHT_PASS",
            "module":args.module,
            "regime":"fixed_choice",
            "array_id":args.array_id,
            "quantizer":qz,
            "condition_id":cid,
            "model_tag":model,
            "layer":layer,
            "basis":str(bp),
            "input_fingerprint":fp,
        },indent=2))
        return

    reg=rc.get_quant_registry(qz)
    causal,pipe=rc.load_quant_modules(qz)
    target=rc.get_causal_target(reg,cid,layer)

    fp_model,q_model,tok,model_entry,_=causal.load_models(reg,target)

    fp_model.eval()
    q_model.eval()

    label_ids=causal.validate_label_ids(tok,model_entry)
    pad_id=int(tok.pad_token_id)

    scoring=rc.load_json(WS/"protocol/evaluation_scoring_v1.json")

    formal_root=rc.FORMAL_ROOTS[qz]
    fp_collect=formal_root/"collection"/f"fp__{model}"
    q_collect=formal_root/"collection"/f"q__{cid}"

    fp_collection_manifest=rc.load_json(fp_collect/"manifest.json")
    q_collection_manifest=rc.load_json(q_collect/"manifest.json")

    fp_collection_bs=int(fp_collection_manifest["batch_size"])
    q_collection_bs=int(q_collection_manifest["batch_size"])

    if fp_collection_bs != q_collection_bs:
        raise RuntimeError(
            f"fixed collection batch-size mismatch: "
            f"fp={fp_collection_bs} q={q_collection_bs}"
        )

    collection_bs=fp_collection_bs

    # Use the ACTUAL frozen formal-collection batch size recorded in the
    # collection manifests.  Do not infer it from source-code defaults.
    if collection_bs < 1:
        raise RuntimeError(
            f"invalid frozen fixed collection batch size: {collection_bs}"
        )

    print(
        f"FIXED_ZERO_REPLAY_COLLECTION_BATCH_SIZE={collection_bs}",
        flush=True,
    )

    rb=2 if qz=="gptq" else 1

    task_manifest={}
    fold_map_details={}

    try:
        with torch.inference_mode():
            for task_entry in reg["tasks"]:
                task=task_entry["task"]

                all_rows=rc.read_jsonl(Path(task_entry["data_path"]))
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
                fbeh=rc.read_jsonl(fp_collect/task/"behavior.jsonl")
                qbeh=rc.read_jsonl(q_collect/task/"behavior.jsonl")

                if fh["row_ids"]!=qh["row_ids"]:
                    raise RuntimeError(f"fixed row mismatch {task}")

                base_folds=[int(x) for x in fh["fold_ids"]]
                if base_folds != [int(x) for x in qh["fold_ids"]]:
                    raise RuntimeError(f"fixed baseline fold mismatch {task}")

                rowmap={r["id"]:r for r in all_rows}
                rows=[rowmap[rid] for rid in fh["row_ids"]]

                token_lists=[
                    tok(
                        pipe.build_prompt(r,scoring),
                        add_special_tokens=False,
                    ).input_ids
                    for r in rows
                ]

                option_counts=[len(r["options"]) for r in rows]

                fp_pred=np.asarray(
                    [int(x["pred_idx"]) for x in fbeh],
                    dtype=np.int16,
                )
                q_pred=np.asarray(
                    [int(x["pred_idx"]) for x in qbeh],
                    dtype=np.int16,
                )

                if args.module=="p5":
                    folds,fmp,fmsha,align=load_alt_folds(
                        "fixed_choice",
                        seed,
                        task,
                        fh["row_ids"],
                    )
                    fold_map_details[task]={
                        "path":str(fmp),
                        "sha256":fmsha,
                        "alignment":align,
                    }
                else:
                    folds=base_folds

                fps=fh["states"][layer].float()
                qs=qh["states"][layer].float()

                n=len(rows)
                if len(fp_pred)!=n or len(q_pred)!=n:
                    raise RuntimeError(f"behavior length drift {task}")

                # Engineering zero gate, amended:
                # replay sentinel rows inside their ORIGINAL frozen collection
                # batch blocks and use a TRUE no-hook/no-patch forward.
                #
                # This prevents batch-geometry and hidden-state-clone numerical
                # drift from being misclassified as a zero-patch behavioral
                # change. Scientific rank-16 intervention semantics are
                # unchanged.
                si=sentinel_indices(folds)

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
                        != q_pred[si]
                    ).sum()
                )

                fbad=int(
                    (
                        zf.astype(np.int16)
                        != fp_pred[si]
                    ).sum()
                )

                if qbad or fbad:
                    raise RuntimeError(
                        f"fixed O1-aligned zero sentinel mismatch {task}: "
                        f"q={qbad} fp={fbad}"
                    )

                qout=torch.full((n,1),-1,dtype=torch.int16)
                fout=torch.full_like(qout,-1)
                pnorm=torch.empty(n,dtype=torch.float32)

                for st in range(0,n,rb):
                    en=min(n,st+rb)

                    vals=[]
                    for i in range(st,en):
                        B=basis16(
                            args.module,
                            "fixed_choice",
                            basis,
                            layer,
                            folds[i],
                        )
                        delta=(fps[i]-qs[i]).float()
                        p=rc.projection(delta,B).float()
                        vals.append(p)
                        pnorm[i]=float(p.norm())

                    P=torch.stack(vals,0).unsqueeze(1)

                    pq,_=causal.run_patch_grid(
                        q_model,
                        token_lists[st:en],
                        option_counts[st:en],
                        label_ids,
                        layer,
                        P,
                        ["rank16"],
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
                        ["rank16"],
                        pad_id,
                        1,
                    )

                    qout[st:en]=pq
                    fout[st:en]=pf

                flip=np.nonzero(fp_pred!=q_pred)[0].astype(np.int64)

                payload={
                    "format":"revision_basis_r16_causal_v1",
                    "module":args.module,
                    "regime":"fixed_choice",
                    "fold_seed":seed,
                    "quantizer":qz,
                    "condition_id":cid,
                    "model_tag":model,
                    "layer":layer,
                    "task":task,
                    "row_ids":fh["row_ids"],
                    "baseline_fold_ids":base_folds,
                    "causal_fold_ids":folds,
                    "fp_pred":torch.from_numpy(fp_pred),
                    "q_pred":torch.from_numpy(q_pred),
                    "flip_row_indices":torch.from_numpy(flip),
                    "method_names":["rank16"],
                    "q_patched_pred":qout,
                    "fp_patched_pred":fout,
                    "patch_norm":pnorm,
                }

                pp=out/task/"causal.pt"
                save_torch(pp,payload)

                task_manifest[task]={
                    "rows":n,
                    "natural_flips":int(len(flip)),
                    "zero_q_mismatch":0,
                    "zero_fp_mismatch":0,
                    "path":str(pp),
                    "sha256":sha(pp),
                }

                print(json.dumps({
                    "event":"revision_basis_task",
                    "module":args.module,
                    "regime":"fixed_choice",
                    "array_id":args.array_id,
                    "task":task,
                    **task_manifest[task],
                }),flush=True)

                del payload,qout,fout,fps,qs
                gc.collect()
                torch.cuda.empty_cache()

    finally:
        del q_model,fp_model
        gc.collect()
        torch.cuda.empty_cache()

    manifest={
        "status":"PASS",
        "artifact_type":"revision_basis_r16_causal",
        "module":args.module,
        "regime":"fixed_choice",
        "array_id":args.array_id,
        "cell_index":ci,
        "fold_seed":seed,
        "quantizer":qz,
        "condition_id":cid,
        "model_tag":model,
        "layer":layer,
        "rank":16,
        "basis_path":str(bp),
        "basis_sha256":sha(bp),
        "fold_maps":fold_map_details,
        "tasks":task_manifest,
        "input_fingerprint":fp,
        "worker_sha256":prov["worker_sha256"],
        "execution_spec_sha256":prov["execution_spec_sha256"],
        "registry_sha256":prov["registry_sha256"],
        "gpu":torch.cuda.get_device_name(0),
        "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id":os.environ.get("SLURM_ARRAY_TASK_ID"),
    }

    save_json(mp,manifest)

    print(
        "REVISION_BASIS_R16_CAUSAL_PASS=true",
        args.module,
        "fixed_choice",
        args.array_id,
    )


def run_open(args,row,rp):
    import ov_common as ov

    ci=int(row["cell_index"])
    seed=int(row["seed"])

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
        raise RuntimeError("open registry/cell drift")

    bp=basis_path(args.module,"open_vocab",seed,model)
    basis=torch.load(bp,map_location="cpu",weights_only=False)

    fmap_meta={}
    if args.module=="p5":
        for task in ov.TASKS:
            p=alt_fold_path("open_vocab",seed,task)
            fmap_meta[task]={"path":str(p),"sha256":sha(p)}

    prov={
        "module":args.module,
        "regime":"open_vocab",
        "seed":seed,
        "basis_path":str(bp),
        "basis_sha256":sha(bp),
        "fold_maps":fmap_meta,
        "worker_sha256":sha(Path(__file__).resolve()),
        "execution_spec_sha256":sha(EXEC_SPEC),
        "registry_sha256":sha(rp),
    }
    fp=input_fingerprint(prov)

    out=output_root(
        args.module,"open_vocab",seed,qz,cid,layer
    )
    mp=out/"manifest.json"

    if mp.is_file():
        old=json.load(open(mp))
        if old.get("status")=="PASS" and old.get("input_fingerprint")==fp:
            print(
                "REVISION_BASIS_CAUSAL_REUSE_PASS=true",
                args.module,"open_vocab",args.array_id,
            )
            return
        raise RuntimeError(f"existing non-reusable artifact {mp}")

    if args.preflight:
        print(json.dumps({
            "status":"PREFLIGHT_PASS",
            "module":args.module,
            "regime":"open_vocab",
            "array_id":args.array_id,
            "quantizer":qz,
            "condition_id":cid,
            "model_tag":model,
            "layer":layer,
            "basis":str(bp),
            "input_fingerprint":fp,
        },indent=2))
        return

    if int(contract["execution"]["causal_row_batch"])!=8:
        raise RuntimeError("unexpected frozen open causal row batch")
    if int(contract["execution"]["causal_method_batch"])!=1:
        raise RuntimeError("unexpected frozen open causal method batch")

    qreg=ov.get_quant_registry(qz)
    causal,pipe=ov.load_quant_modules(qz)
    target=ov.get_causal_target(qreg,cid,layer)

    fp_model,q_model,tok,_me,_=causal.load_models(qreg,target)

    fp_model.eval()
    q_model.eval()
    fp_model.config.use_cache=False
    q_model.config.use_cache=False

    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError("no pad/eos")
        tok.pad_token=tok.eos_token

    pad_id=int(tok.pad_token_id)

    task_manifest={}
    fold_map_details={}

    try:
        for task in ov.TASKS:
            fc=ov.load_collection(fp_tid,task)
            qc=ov.load_collection(q_tid,task)

            if fc["row_ids"]!=qc["row_ids"]:
                raise RuntimeError(f"open row mismatch {task}")

            tc=ov.load_token_cache(model,task)
            if tc["row_ids"]!=fc["row_ids"]:
                raise RuntimeError(f"token-cache mismatch {task}")

            base_folds=ov.aligned_folds(task,fc["row_ids"])

            if args.module=="p5":
                folds,fmp,fmsha,align=load_alt_folds(
                    "open_vocab",
                    seed,
                    task,
                    fc["row_ids"],
                )
                fold_map_details[task]={
                    "path":str(fmp),
                    "sha256":fmsha,
                    "alignment":align,
                }
            else:
                folds=base_folds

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

            # Minimal engineering zero gate: one row from each causal fold.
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
                f"revision basis {args.module} {cid} {task} Q",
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
                f"revision basis {args.module} {cid} {task} FP",
            )

            rows=[]
            pnorm=[]

            for i in range(n):
                B=basis16(
                    args.module,
                    "open_vocab",
                    basis,
                    layer,
                    folds[i],
                )
                delta=(fps[i]-qs[i]).float()
                p=ov.projection(delta,B).float()
                rows.append(p)
                pnorm.append(float(p.norm()))

            P=torch.stack(rows,0).unsqueeze(1)

            idx=list(range(n))

            qout=ov.run_o1_aligned_patch_subset(
                q_model,
                pipe,
                tc["token_lists"],
                idx,
                layer,
                P,
                pad_id,
                source_batch_size=8,
                method_batch=1,
            )

            fout=ov.run_o1_aligned_patch_subset(
                fp_model,
                pipe,
                tc["token_lists"],
                idx,
                layer,
                -P,
                pad_id,
                source_batch_size=8,
                method_batch=1,
            )

            flip=np.nonzero(fp_pred!=q_pred)[0].astype(np.int64)

            payload={
                "format":"revision_basis_r16_causal_v1",
                "module":args.module,
                "regime":"open_vocab",
                "fold_seed":seed,
                "quantizer":qz,
                "condition_id":cid,
                "model_tag":model,
                "layer":layer,
                "task":task,
                "row_ids":fc["row_ids"],
                "baseline_analysis_folds":base_folds,
                "causal_analysis_folds":folds,
                "fp_pred":torch.from_numpy(fp_pred.astype(np.int32)),
                "q_pred":torch.from_numpy(q_pred.astype(np.int32)),
                "flip_row_indices":torch.from_numpy(flip),
                "method_names":["rank16"],
                "q_patched_pred":qout,
                "fp_patched_pred":fout,
                "patch_norm":torch.tensor(pnorm),
            }

            pp=out/task/"causal.pt"
            save_torch(pp,payload)

            task_manifest[task]={
                "rows":n,
                "natural_flips":int(len(flip)),
                "zero_q_mismatch":0,
                "zero_fp_mismatch":0,
                "path":str(pp),
                "sha256":sha(pp),
            }

            print(json.dumps({
                "event":"revision_basis_task",
                "module":args.module,
                "regime":"open_vocab",
                "array_id":args.array_id,
                "task":task,
                **task_manifest[task],
            }),flush=True)

            del payload,P,qout,fout,fps,qs,fc,qc
            gc.collect()
            torch.cuda.empty_cache()

    finally:
        del q_model,fp_model
        gc.collect()
        torch.cuda.empty_cache()

    manifest={
        "status":"PASS",
        "artifact_type":"revision_basis_r16_causal",
        "module":args.module,
        "regime":"open_vocab",
        "array_id":args.array_id,
        "cell_index":ci,
        "fold_seed":seed,
        "quantizer":qz,
        "condition_id":cid,
        "model_tag":model,
        "layer":layer,
        "rank":16,
        "basis_path":str(bp),
        "basis_sha256":sha(bp),
        "fold_maps":fold_map_details,
        "tasks":task_manifest,
        "input_fingerprint":fp,
        "worker_sha256":prov["worker_sha256"],
        "execution_spec_sha256":prov["execution_spec_sha256"],
        "registry_sha256":prov["registry_sha256"],
        "gpu":torch.cuda.get_device_name(0),
        "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id":os.environ.get("SLURM_ARRAY_TASK_ID"),
    }

    save_json(mp,manifest)

    print(
        "REVISION_BASIS_R16_CAUSAL_PASS=true",
        args.module,
        "open_vocab",
        args.array_id,
    )


def main():
    global array_id

    ap=argparse.ArgumentParser()
    ap.add_argument("--module",choices=["p5","plain"],required=True)
    ap.add_argument("--array-id",type=int,required=True)
    ap.add_argument("--preflight",action="store_true")
    args=ap.parse_args()

    array_id=args.array_id

    row,rp=resolve(args.module,args.array_id)
    regime=row["regime"]

    if regime=="fixed_choice":
        run_fixed(args,row,rp)
    elif regime=="open_vocab":
        run_open(args,row,rp)
    else:
        raise RuntimeError(regime)


if __name__=="__main__":
    main()
