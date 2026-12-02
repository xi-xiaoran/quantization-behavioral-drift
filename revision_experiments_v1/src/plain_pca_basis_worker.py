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

SEED=4242
RHO=0.95
CAUSAL_RANK=16

sys.path.insert(
    0,
    str(WS/"reviewer_controls_v1/formal_src")
)
import rc_common as rc

sys.path.insert(
    0,
    str(WS/"open_vocab_v1/mechanism_v1/src")
)
import ov_common as ov


def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def save_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2))
    os.replace(tmp,p)


def save_torch(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,p)


def orthonormal_overlap(A,B):
    if A.shape!=B.shape:
        return 0.0
    if A.shape[1]==0:
        return 1.0

    A=A.float()
    B=B.float()

    QA=torch.linalg.qr(
        A,
        mode="reduced",
    ).Q

    QB=torch.linalg.qr(
        B,
        mode="reduced",
    ).Q

    x=QA.T@QB

    return float(
        x.norm(p="fro").square()
        /float(A.shape[1])
    )


def fixed_fit(target, smoke, device):

    tid=target["target_id"]
    layers=[int(x) for x in target["selected_layers"]]

    old=torch.load(
        Path(target["basis_root"])/"bases.pt",
        map_location="cpu",
        weights_only=False,
    )

    cache_root=(
        WS/
        "reviewer_controls_v1/B_basis_sensitivity/"
        "bases/spectral_cache"/tid
    )

    out={
        "format":"revision_plain_pca_fixed_v1",
        "regime":"fixed_choice",
        "target_id":tid,
        "model_tag":target["model_tag"],
        "side":target["side"],
        "condition_id":target["condition_id"],
        "rho":RHO,
        "task_support_filter":False,
        "original_rank_cap":48,
        "stored_prefix_rank":CAUSAL_RANK,
        "layers":{},
    }

    manifest={}

    for layer in (layers[:1] if smoke else layers):

        out["layers"][str(layer)]={}
        manifest[str(layer)]={}

        for fold in ([0] if smoke else range(5)):

            cp=cache_root/f"layer_{layer}"/f"fold_{fold}.pt"

            if not cp.is_file():
                raise RuntimeError(
                    f"missing fixed spectral cache: {cp}"
                )

            c=torch.load(
                cp,
                map_location="cpu",
                weights_only=False,
            )

            B99=c["B99"].float()
            cumulative=(
                c["cumulative_variance_to_k99"]
                .float()
            )

            k=int(
                torch.searchsorted(
                    cumulative,
                    torch.tensor(
                        RHO,
                        dtype=cumulative.dtype,
                    ),
                ).item()
            )+1

            k=max(
                1,
                min(k,B99.shape[1]),
            )

            full_rank=min(k,48)
            stored_rank=min(
                CAUSAL_RANK,
                full_rank,
            )

            B16=(
                B99[:,:stored_rank]
                .contiguous()
                .float()
            )

            oldcell=(
                old["layers"]
                [str(layer)]
                [str(fold)]
            )

            old_k=int(
                oldcell["retained_pooled_pca_k"]
            )

            if old_k!=k:
                raise RuntimeError(
                    f"fixed candidate-k reproduction failed "
                    f"{tid} L{layer} F{fold}: "
                    f"old={old_k} new={k}"
                )

            out["layers"][str(layer)][str(fold)]={
                "candidate_pca_k":k,
                "plain_pca_full_rank":full_rank,
                "stored_prefix_rank":stored_rank,
                "basis_prefix":B16,
                "source_spectral_cache":str(cp),
                "source_spectral_cache_sha256":
                    sha256_file(cp),
            }

            manifest[str(layer)][str(fold)]={
                "candidate_k":k,
                "plain_pca_full_rank":full_rank,
                "stored_prefix_rank":stored_rank,
                "candidate_k_reproduction_pass":True,
            }

            print(json.dumps({
                "event":"plain_pca_fixed",
                "target":tid,
                "layer":layer,
                "fold":fold,
                "candidate_k":k,
                "full_rank":full_rank,
                "stored_rank":stored_rank,
            }),flush=True)

    return out,manifest


def open_fit(target, smoke, device):

    tid=target["target_id"]
    layers=[int(x) for x in target["selected_layers"]]

    task_payload={}

    for task in ov.TASKS:

        c=ov.load_collection(tid,task)

        folds=[
            int(x)
            for x in ov.aligned_folds(
                task,
                c["row_ids"],
            )
        ]

        task_payload[task]=(c,folds)

    old_path=(
        ov.MECH/
        "bases/full"/tid/"bases.pt"
    )

    old=torch.load(
        old_path,
        map_location="cpu",
        weights_only=False,
    )

    out={
        "format":"revision_plain_pca_open_vocab_v1",
        "regime":"open_vocab",
        "target_id":tid,
        "model_tag":target["model_tag"],
        "side":target["side"],
        "condition_id":target["condition_id"],
        "rho":RHO,
        "task_support_filter":False,
        "original_rank_cap":"uncapped",
        "stored_prefix_rank":CAUSAL_RANK,
        "layers":{},
    }

    manifest={}

    for layer in (layers[:1] if smoke else layers):

        out["layers"][str(layer)]={}
        manifest[str(layer)]={}

        for fold in ([0] if smoke else range(5)):

            centered={}
            scaled=[]

            for task in ov.TASKS:

                c,folds=task_payload[task]

                idx=[
                    i
                    for i,f in enumerate(folds)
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
                    z/math.sqrt(
                        float(z.shape[0])
                    )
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
                    f"{tid} L{layer} F{fold}"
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
                    "invalid PCA variance"
                )

            cumulative=(
                torch.cumsum(var,0)/total
            )

            k=int(
                torch.searchsorted(
                    cumulative,
                    torch.tensor(
                        RHO,
                        device=device,
                        dtype=cumulative.dtype,
                    ),
                ).item()
            )+1

            k=max(
                1,
                min(k,vh.shape[0]),
            )

            PB=vh[:k].T.contiguous()

            # -----------------------------------------------
            # Hard reproduction gate:
            # reconstruct the original task-supported basis.
            # -----------------------------------------------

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
                    vv/
                    vv.sum().clamp_min(1e-12)
                )

            rel=torch.stack(rels,0)

            tau=0.10/float(k)

            support=(
                (rel>=tau).sum(0)
                >=len(ov.TASKS)
            )

            idx=torch.nonzero(
                support,
                as_tuple=False,
            ).flatten()

            oldcell=(
                old["layers"]
                [str(layer)]
                [str(fold)]
                ["uncapped"]
            )

            old_k=int(
                oldcell["candidate_pca_k"]
            )

            if old_k!=k:
                raise RuntimeError(
                    f"open candidate-k reproduction failed "
                    f"{tid} L{layer} F{fold}: "
                    f"old={old_k} new={k}"
                )

            supported_new=PB[:,idx]

            supported_old=(
                oldcell["basis"]
                .to(
                    device=device,
                    dtype=torch.float32,
                )
            )

            overlap=orthonormal_overlap(
                supported_old,
                supported_new,
            )

            if (
                supported_old.shape!=
                supported_new.shape
                or overlap<0.999
            ):
                raise RuntimeError(
                    f"open supported-basis reproduction "
                    f"failed {tid} L{layer} F{fold}: "
                    f"old={tuple(supported_old.shape)} "
                    f"new={tuple(supported_new.shape)} "
                    f"overlap={overlap}"
                )

            stored_rank=min(
                CAUSAL_RANK,
                k,
            )

            B16=(
                PB[:,:stored_rank]
                .detach()
                .cpu()
                .float()
                .contiguous()
            )

            out["layers"][str(layer)][str(fold)]={
                "candidate_pca_k":k,
                "plain_pca_full_rank":k,
                "stored_prefix_rank":
                    stored_rank,
                "basis_prefix":B16,
                "baseline_supported_rank":
                    int(idx.numel()),
                "baseline_supported_overlap":
                    overlap,
            }

            manifest[str(layer)][str(fold)]={
                "candidate_k":k,
                "plain_pca_full_rank":k,
                "stored_prefix_rank":
                    stored_rank,
                "baseline_supported_rank":
                    int(idx.numel()),
                "baseline_supported_overlap":
                    overlap,
            }

            print(json.dumps({
                "event":"plain_pca_open",
                "target":tid,
                "layer":layer,
                "fold":fold,
                "candidate_k":k,
                "plain_rank":k,
                "stored_rank":stored_rank,
                "baseline_supported_rank":
                    int(idx.numel()),
                "baseline_overlap":
                    overlap,
            }),flush=True)

            del (
                pooled,_u,s,vh,var,total,
                cumulative,PB,rel,rels,
                supported_new,supported_old,
                centered,scaled,
            )

            gc.collect()
            torch.cuda.empty_cache()

    return out,manifest


def main():

    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--regime",
        choices=["fixed_choice","open_vocab"],
        required=True,
    )

    ap.add_argument(
        "--target-index",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--smoke-one-cell",
        action="store_true",
    )

    args=ap.parse_args()

    if args.regime=="fixed_choice":
        targets=(
            rc.formal_registry()
            ["B_spectral_targets"]
        )
    else:
        targets=(
            ov.mechanism_registry()
            ["basis_targets"]
        )

    target=targets[args.target_index]

    mode=(
        "smoke"
        if args.smoke_one_cell
        else "full"
    )

    root=(
        NEW/
        "02_plain_pca/bases"/
        mode/
        args.regime/
        target["target_id"]
    )

    bp=root/"bases.pt"
    mp=root/"manifest.json"

    if mp.is_file():
        m=json.loads(mp.read_text())

        if m.get("status")=="PASS":
            print(
                "PLAIN_PCA_REUSE_PASS=true",
                mode,
                args.regime,
                target["target_id"],
            )
            return

        raise RuntimeError(
            f"existing non-PASS artifact {mp}"
        )

    device=torch.device("cuda:0")

    if args.regime=="fixed_choice":
        payload,layers=fixed_fit(
            target,
            args.smoke_one_cell,
            device,
        )
    else:
        payload,layers=open_fit(
            target,
            args.smoke_one_cell,
            device,
        )

    save_torch(bp,payload)

    protocol=(
        NEW/
        "00_protocol/"
        "CURRENT_EFFECTIVE_PROTOCOL.json"
    )

    manifest={
        "status":"PASS",
        "artifact_type":
            "revision_plain_pca_basis",
        "mode":mode,
        "regime":args.regime,
        "target_index":
            args.target_index,
        "target_id":
            target["target_id"],
        "model_tag":
            target["model_tag"],
        "side":
            target["side"],
        "layers":layers,
        "rho":RHO,
        "task_support_filter":False,
        "causal_rank":CAUSAL_RANK,
        "basis_path":str(bp),
        "basis_sha256":
            sha256_file(bp),
        "worker_sha256":
            sha256_file(Path(__file__)),
        "effective_protocol_sha256":
            sha256_file(protocol),
        "gpu":
            torch.cuda.get_device_name(0),
        "slurm_job_id":
            os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id":
            os.environ.get(
                "SLURM_ARRAY_TASK_ID"
            ),
    }

    save_json(mp,manifest)

    print(
        "PLAIN_PCA_BASIS_PASS=true",
        mode,
        args.regime,
        target["target_id"],
    )


if __name__=="__main__":
    main()
