#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import ov_common as ov


ROOT=Path("/path/to/root")
WS=ROOT/"workspace"
NEW=WS/"revision_experiments_v1"
MECH=WS/"open_vocab_v1/mechanism_v1"
MOD=NEW/"11_plain_pca_complete_spectrum"

REG=MOD/"PLAIN_PCA_COMPLETE_BASIS_REGISTRY.tsv"
SPEC=MOD/"protocol/PLAIN_PCA_COMPLETE_SPECTRUM_SPEC_v1.json"

RHO=0.95
SEED=4242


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
    q.write_text(json.dumps(x,indent=2,sort_keys=True)+"\n")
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

    hits=[r for r in rows if int(r["array_id"])==aid]

    if len(hits)!=1:
        raise RuntimeError(
            f"registry lookup failed id={aid}: {hits}"
        )

    return hits[0]


def subspace_overlap(A,B):
    A=A.float()
    B=B.float()

    if A.shape!=B.shape:
        return 0.0

    QA=torch.linalg.qr(A,mode="reduced").Q
    QB=torch.linalg.qr(B,mode="reduced").Q

    return float(
        (QA.T@QB).norm(p="fro").square()
        /float(A.shape[1])
    )


def get_k95(cumulative,max_rank):
    k=int(
        torch.searchsorted(
            cumulative,
            torch.tensor(
                RHO,
                device=cumulative.device,
                dtype=cumulative.dtype,
            ),
        ).item()
    )+1

    return max(1,min(k,int(max_rank)))


def fixed_basis(row):
    model=row["model_tag"]
    tid=row["target_id"]
    layer=int(row["layer"])

    old_path=(
        NEW/"02_plain_pca/bases/full/fixed_choice"/
        tid/"bases.pt"
    )

    old=torch.load(
        old_path,
        map_location="cpu",
        weights_only=False,
    )

    payload={
        "format":
            "plain_pca_complete_endpoint_fixed_v1",
        "regime":"fixed_choice",
        "target_id":tid,
        "model_tag":model,
        "layer":layer,
        "rho":RHO,
        "task_support_filter":False,
        "endpoint_policy":
            "fold-local uncapped pooled-PCA k95",
        "folds":{},
    }

    ranks=[]

    for fold in range(5):
        cp=(
            WS/
            "reviewer_controls_v1/B_basis_sensitivity/"
            "bases/spectral_cache"/tid/
            f"layer_{layer}"/f"fold_{fold}.pt"
        )

        if not cp.is_file():
            raise RuntimeError(
                f"missing spectral cache {cp}"
            )

        c=torch.load(
            cp,
            map_location="cpu",
            weights_only=False,
        )

        B99=c["B99"].float().contiguous()
        cumulative=(
            c["cumulative_variance_to_k99"]
            .float()
        )

        k=get_k95(
            cumulative,
            B99.shape[1],
        )

        oldcell=(
            old["layers"][str(layer)][str(fold)]
        )

        if int(oldcell["candidate_pca_k"])!=k:
            raise RuntimeError(
                f"fixed candidate-k drift "
                f"{model} fold={fold}: "
                f"{oldcell['candidate_pca_k']} != {k}"
            )

        B=B99[:,:k].contiguous().float()

        if B.shape[1]<16:
            raise RuntimeError(
                f"fixed endpoint <16 {model} fold={fold}"
            )

        old16=oldcell["basis_prefix"].float()

        ov16=subspace_overlap(
            old16,
            B[:,:16],
        )

        if ov16<0.999999:
            raise RuntimeError(
                f"fixed r16 reproduction failure "
                f"{model} fold={fold}: {ov16}"
            )

        payload["folds"][str(fold)]={
            "endpoint_rank":k,
            "basis":B,
            "r16_reproduction_overlap":ov16,
            "source_spectral_cache":str(cp),
            "source_spectral_cache_sha256":
                sha(cp),
        }

        ranks.append(k)

        print(json.dumps({
            "event":"plain_complete_fixed",
            "model":model,
            "layer":layer,
            "fold":fold,
            "endpoint_rank":k,
            "r16_overlap":ov16,
        }),flush=True)

    return payload,ranks


def open_basis(row,device):
    model=row["model_tag"]
    tid=row["target_id"]
    layer=int(row["layer"])

    old_plain_path=(
        NEW/"02_plain_pca/bases/full/open_vocab"/
        tid/"bases.pt"
    )

    old_plain=torch.load(
        old_plain_path,
        map_location="cpu",
        weights_only=False,
    )

    mech_path=(
        MECH/"bases/full"/tid/"bases.pt"
    )

    mech=torch.load(
        mech_path,
        map_location="cpu",
        weights_only=False,
    )

    task_payload={}

    for task in ov.TASKS:
        c=ov.load_collection(tid,task)

        folds=[
            int(x)
            for x in ov.aligned_folds(
                task,c["row_ids"]
            )
        ]

        task_payload[task]=(c,folds)

    payload={
        "format":
            "plain_pca_complete_endpoint_open_v1",
        "regime":"open_vocab",
        "target_id":tid,
        "model_tag":model,
        "layer":layer,
        "rho":RHO,
        "task_support_filter":False,
        "endpoint_policy":
            "fold-local uncapped pooled-PCA k95",
        "folds":{},
    }

    ranks=[]

    for fold in range(5):
        centered={}
        scaled=[]

        for task in ov.TASKS:
            c,folds=task_payload[task]

            idx=[
                i for i,f in enumerate(folds)
                if int(f)!=fold
            ]

            x=(
                c["states"][layer][idx]
                .float()
                .contiguous()
            )

            z=x-x.mean(0)
            centered[task]=z

            scaled.append(
                z/math.sqrt(float(z.shape[0]))
            )

        pooled=torch.cat(
            scaled,
            dim=0,
        ).to(
            device=device,
            dtype=torch.float32,
        )

        if not torch.isfinite(pooled).all():
            raise RuntimeError(
                f"non-finite pooled matrix "
                f"{model} fold={fold}"
            )

        torch.manual_seed(
            SEED+layer*100+fold
        )
        torch.cuda.manual_seed_all(
            SEED+layer*100+fold
        )

        _u,s,vh=torch.linalg.svd(
            pooled,
            full_matrices=False,
        )

        var=s.square()
        total=var.sum()

        if (
            not torch.isfinite(total)
            or float(total)<=0
        ):
            raise RuntimeError(
                f"invalid PCA variance "
                f"{model} fold={fold}"
            )

        cumulative=torch.cumsum(var,0)/total

        k=get_k95(
            cumulative,
            vh.shape[0],
        )

        PB=vh[:k].T.contiguous()

        oldcell=(
            old_plain["layers"]
            [str(layer)][str(fold)]
        )

        if int(oldcell["candidate_pca_k"])!=k:
            raise RuntimeError(
                f"open candidate-k drift "
                f"{model} fold={fold}: "
                f"{oldcell['candidate_pca_k']} != {k}"
            )

        old16=oldcell["basis_prefix"].to(
            device=device,
            dtype=torch.float32,
        )

        ov16=subspace_overlap(
            old16,
            PB[:,:16],
        )

        if ov16<0.999:
            raise RuntimeError(
                f"open r16 reproduction failure "
                f"{model} fold={fold}: {ov16}"
            )

        # Historical supported basis is a reproduction gate only.
        rels=[]

        for task in ov.TASKS:
            proj=(
                centered[task]
                .to(
                    device=device,
                    dtype=torch.float32,
                )
                @PB
            )

            vv=proj.var(
                0,
                unbiased=False,
            )

            rels.append(
                vv/vv.sum().clamp_min(1e-12)
            )

        rel=torch.stack(rels,0)

        tau=0.10/float(k)

        support=(
            (rel>=tau).sum(0)
            >=len(ov.TASKS)
        )

        support_idx=torch.nonzero(
            support,
            as_tuple=False,
        ).flatten()

        supported_new=PB[:,support_idx]

        supported_old=(
            mech["layers"]
            [str(layer)][str(fold)]
            ["uncapped"]["basis"]
            .to(
                device=device,
                dtype=torch.float32,
            )
        )

        ovs=subspace_overlap(
            supported_old,
            supported_new,
        )

        if (
            supported_old.shape
            != supported_new.shape
            or ovs<0.999
        ):
            raise RuntimeError(
                f"supported-basis reproduction failure "
                f"{model} fold={fold}: "
                f"old={tuple(supported_old.shape)} "
                f"new={tuple(supported_new.shape)} "
                f"overlap={ovs}"
            )

        B=(
            PB.detach()
            .cpu()
            .float()
            .contiguous()
        )

        payload["folds"][str(fold)]={
            "endpoint_rank":k,
            "basis":B,
            "r16_reproduction_overlap":ov16,
            "historical_supported_rank":
                int(support_idx.numel()),
            "historical_supported_overlap":
                ovs,
        }

        ranks.append(k)

        print(json.dumps({
            "event":"plain_complete_open",
            "model":model,
            "layer":layer,
            "fold":fold,
            "endpoint_rank":k,
            "r16_overlap":ov16,
            "supported_rank":
                int(support_idx.numel()),
            "supported_overlap":ovs,
        }),flush=True)

        del (
            pooled,_u,s,vh,var,total,
            cumulative,PB,rel,
            rels,support,support_idx,
            supported_new,supported_old,
            centered,scaled,
        )

        gc.collect()
        torch.cuda.empty_cache()

    return payload,ranks


def main():
    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--array-id",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--device",
        choices=["cpu","cuda"],
        required=True,
    )

    args=ap.parse_args()

    if not SPEC.is_file():
        raise RuntimeError(
            f"missing spec {SPEC}"
        )

    spec=json.load(open(SPEC))

    if spec.get("status")!="FROZEN":
        raise RuntimeError("spec is not FROZEN")

    row=registry_row(args.array_id)

    regime=row["regime"]
    model=row["model_tag"]
    tid=row["target_id"]
    layer=int(row["layer"])

    if regime=="open_vocab":
        if args.device!="cuda":
            raise RuntimeError(
                "open reconstruction requires CUDA"
            )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

        device=torch.device("cuda")

    else:
        if args.device!="cpu":
            raise RuntimeError(
                "fixed reconstruction is CPU-only"
            )

        device=torch.device("cpu")

    outroot=(
        MOD/"bases"/regime/tid
    )

    bp=outroot/"bases.pt"
    mp=outroot/"manifest.json"

    if mp.is_file():
        old=json.load(open(mp))

        if old.get("status")=="PASS":
            print(
                "PLAIN_PCA_COMPLETE_BASIS_REUSE_PASS=true",
                args.array_id,
                regime,
                model,
            )
            return

        raise RuntimeError(
            f"existing non-PASS artifact {mp}"
        )

    if regime=="fixed_choice":
        payload,ranks=fixed_basis(row)
    else:
        payload,ranks=open_basis(
            row,
            device,
        )

    save_torch(bp,payload)

    manifest={
        "status":"PASS",
        "artifact":
            "plain_pca_complete_endpoint_basis_v1",
        "array_id":args.array_id,
        "regime":regime,
        "model_tag":model,
        "target_id":tid,
        "layer":layer,
        "rho":RHO,
        "task_support_filter":False,
        "endpoint_policy":
            "fold-local uncapped pooled-PCA k95",
        "endpoint_ranks":ranks,
        "endpoint_rank_min":min(ranks),
        "endpoint_rank_max":max(ranks),
        "basis_path":str(bp),
        "basis_sha256":sha(bp),
        "registry_sha256":sha(REG),
        "spec_sha256":sha(SPEC),
        "worker_sha256":
            sha(Path(__file__).resolve()),
        "gpu":(
            torch.cuda.get_device_name(0)
            if device.type=="cuda"
            else None
        ),
        "slurm_job_id":
            os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id":
            os.environ.get("SLURM_ARRAY_TASK_ID"),
    }

    save_json(mp,manifest)

    print(
        "PLAIN_PCA_COMPLETE_BASIS_PASS=true",
        args.array_id,
        regime,
        model,
        min(ranks),
        max(ranks),
    )


if __name__=="__main__":
    main()
