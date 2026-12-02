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

NUMERIC_SEED=4242
ALT_SEEDS={4243,4244,4245}


# ------------------------------------------------------------------
# Imports from frozen original workers
# ------------------------------------------------------------------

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


# ------------------------------------------------------------------
# IO
# ------------------------------------------------------------------

def sha256_file(p: Path) -> str:
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def atomic_torch_save(p: Path, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,p)


def atomic_json(p: Path, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(
        json.dumps(obj,indent=2),
        encoding="utf-8",
    )
    os.replace(tmp,p)


def read_map(path: Path):
    if not path.is_file():
        raise RuntimeError(
            f"missing fold map: {path}"
        )

    rows=[]
    with open(path,encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line:
                rows.append(json.loads(line))

    return rows


def aligned_map(
    row_ids,
    path: Path,
    fold_key: str,
):
    rows=read_map(path)

    by_id={}
    for r in rows:
        rid=str(r["id"])
        if rid in by_id:
            raise RuntimeError(
                f"duplicate id in fold map: "
                f"{path} {rid}"
            )
        by_id[rid]=int(r[fold_key])

    ids=[str(x) for x in row_ids]

    if set(ids)!=set(by_id):
        missing=list(set(ids)-set(by_id))[:5]
        extra=list(set(by_id)-set(ids))[:5]

        raise RuntimeError(
            f"row-id mismatch map={path} "
            f"missing={missing} extra={extra}"
        )

    folds=[by_id[x] for x in ids]

    if not all(0 <= x < 5 for x in folds):
        raise RuntimeError(
            f"invalid fold id in {path}"
        )

    return folds


# ------------------------------------------------------------------
# Geometry helpers
# ------------------------------------------------------------------

def projector_overlap(A: torch.Tensor, B: torch.Tensor) -> float:
    A=A.float()
    B=B.float()

    if A.ndim!=2 or B.ndim!=2:
        raise RuntimeError(
            "basis must be matrices"
        )

    if A.shape[0]!=B.shape[0]:
        raise RuntimeError(
            "ambient dimension mismatch"
        )

    if A.shape[1]!=B.shape[1]:
        return 0.0

    r=int(A.shape[1])
    if r==0:
        return 1.0

    # Bases are already selected columns of an orthonormal SVD basis,
    # but QR makes the comparison robust to tiny numerical drift.
    QA=torch.linalg.qr(A,mode="reduced").Q
    QB=torch.linalg.qr(B,mode="reduced").Q

    ov=(
        torch.linalg.norm(
            QA.T@QB,
            ord="fro",
        ).square()
        /float(r)
    )

    return float(ov)


def svd_pooled(
    centered: dict,
    layer: int,
    fold: int,
    device,
):
    scaled=[
        centered[t]
        /math.sqrt(float(centered[t].shape[0]))
        for t in centered
    ]

    pooled=torch.cat(
        scaled,
        dim=0,
    ).to(
        device=device,
        dtype=torch.float32,
    )

    if not torch.isfinite(pooled).all():
        raise RuntimeError(
            "non-finite pooled matrix"
        )

    # IMPORTANT:
    # Only fold assignment changes in P5.
    # Numerical SVD seed stays frozen at original 4242 semantics.
    torch.manual_seed(
        NUMERIC_SEED+layer*100+fold
    )
    torch.cuda.manual_seed_all(
        NUMERIC_SEED+layer*100+fold
    )

    _u,s,vh=torch.linalg.svd(
        pooled,
        full_matrices=False,
    )

    if not torch.isfinite(s).all():
        raise RuntimeError(
            "non-finite singular values"
        )

    var=s.square()
    total=var.sum()

    if (
        not torch.isfinite(total)
        or float(total)<=0
    ):
        raise RuntimeError(
            "non-positive pooled variance"
        )

    cum=torch.cumsum(var,0)/total

    return pooled,s,vh,cum


# ------------------------------------------------------------------
# Fixed-choice basis
# ------------------------------------------------------------------

def fixed_fit(
    target,
    fold_seed: int,
    smoke_one_cell: bool,
    device,
):
    tid=target["target_id"]
    layers=[
        int(x)
        for x in target["selected_layers"]
    ]

    collect=Path(
        target["collection_root"]
    )

    task_payload={}

    for task in rc.TASKS:
        h=torch.load(
            collect/task/"hidden.pt",
            map_location="cpu",
            weights_only=False,
        )

        if fold_seed==4242:
            folds=[
                int(x)
                for x in h["fold_ids"]
            ]
        else:
            mp=(
                NEW/
                "01_p5_alt_folds/folds/"
                "fixed_choice"/
                f"seed_{fold_seed}"/
                f"{task}.jsonl"
            )

            folds=aligned_map(
                h["row_ids"],
                mp,
                "fold",
            )

        if len(folds)!=len(h["row_ids"]):
            raise RuntimeError(
                f"fixed fold length mismatch "
                f"{tid} {task}"
            )

        task_payload[task]=(
            h,
            folds,
        )

    old=None
    if fold_seed==4242:
        old=torch.load(
            Path(target["basis_root"])/"bases.pt",
            map_location="cpu",
            weights_only=False,
        )

    out={
        "format":
            "revision_p5_alt_fold_fixed_basis_v1",
        "regime":"fixed_choice",
        "fold_seed":fold_seed,
        "target_id":tid,
        "model_tag":target["model_tag"],
        "side":target["side"],
        "quantizer":target["quantizer"],
        "condition_id":target["condition_id"],
        "rho":0.95,
        "tau_k":0.10,
        "max_shared_dim":48,
        "layers":{},
    }

    manifest_layers={}

    loop_layers=(
        layers[:1]
        if smoke_one_cell
        else layers
    )

    for layer in loop_layers:
        out["layers"][str(layer)]={}
        manifest_layers[str(layer)]={}

        loop_folds=(
            [0]
            if smoke_one_cell
            else range(5)
        )

        for fold in loop_folds:
            centered={}
            fit_counts={}

            for task in rc.TASKS:
                h,folds=task_payload[task]

                states=h["states"][layer].float()

                keep=[
                    i
                    for i,f in enumerate(folds)
                    if int(f)!=fold
                ]

                x=states[keep].contiguous()

                if x.shape[0]<10:
                    raise RuntimeError(
                        f"too few fixed rows "
                        f"{tid} {task} "
                        f"fold={fold}"
                    )

                z=x-x.mean(0)
                centered[task]=z
                fit_counts[task]=int(z.shape[0])

            pooled,s,vh,cum=svd_pooled(
                centered,
                layer,
                fold,
                device,
            )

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
                min(k,int(vh.shape[0])),
            )

            PB=vh[:k].T.contiguous()

            rels=[]

            for task in rc.TASKS:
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
                >=len(rc.TASKS)
            )

            idx=torch.nonzero(
                support,
                as_tuple=False,
            ).flatten()

            precap=int(idx.numel())

            if precap<=0:
                raise RuntimeError(
                    f"zero fixed shared rank "
                    f"{tid} L{layer} F{fold}"
                )

            if idx.numel()>48:
                score=rel[:,idx].amin(0)

                idx=idx[
                    torch.argsort(
                        score,
                        descending=True,
                    )[:48]
                ].sort().values

            B=(
                PB[:,idx]
                .detach()
                .cpu()
                .float()
                .contiguous()
            )

            relative=(
                rel[:,idx]
                .detach()
                .cpu()
                .float()
                .contiguous()
            )

            overlap=None

            if old is not None:
                Bold=(
                    old["layers"]
                    [str(layer)]
                    [str(fold)]
                    ["basis"]
                    .float()
                )

                overlap=projector_overlap(
                    Bold,
                    B,
                )

                if (
                    Bold.shape!=B.shape
                    or overlap<0.999
                ):
                    raise RuntimeError(
                        "fixed 4242 reproduction "
                        f"failed {tid} "
                        f"L{layer} F{fold}: "
                        f"old={tuple(Bold.shape)} "
                        f"new={tuple(B.shape)} "
                        f"overlap={overlap}"
                    )

            payload={
                "basis":B,
                "retained_pooled_pca_k":
                    int(k),
                "candidate_pca_k":
                    int(k),
                "precap_shared_k":
                    precap,
                "shared_k":
                    int(B.shape[1]),
                "tau":
                    float(tau),
                "rho":
                    0.95,
                "tau_k":
                    0.10,
                "max_shared_dim":
                    48,
                "relative_variance_selected":
                    relative,
                "fit_row_counts":
                    fit_counts,
                "baseline_4242_overlap":
                    overlap,
                "captured_variance_fraction":
                    None,
                "captured_variance_fraction_note":
                    "not used for revision robustness",
            }

            out["layers"][str(layer)][
                str(fold)
            ]=payload

            manifest_layers[str(layer)][
                str(fold)
            ]={
                "candidate_k":int(k),
                "precap_shared_k":
                    precap,
                "shared_k":
                    int(B.shape[1]),
                "baseline_4242_overlap":
                    overlap,
                "fit_row_counts":
                    fit_counts,
            }

            print(
                json.dumps({
                    "event":
                        "fixed_alt_basis",
                    "target":tid,
                    "fold_seed":
                        fold_seed,
                    "layer":layer,
                    "fold":fold,
                    "candidate_k":
                        int(k),
                    "precap":
                        precap,
                    "shared_k":
                        int(B.shape[1]),
                    "baseline_overlap":
                        overlap,
                }),
                flush=True,
            )

            del (
                pooled,s,vh,cum,
                PB,rel,rels,
                centered,
            )

            gc.collect()
            torch.cuda.empty_cache()

    return out,manifest_layers


# ------------------------------------------------------------------
# Open-vocabulary basis
# ------------------------------------------------------------------

def open_materialize(
    PB,
    rel,
    k,
    cap,
):
    tau=0.10/float(k)

    support=(
        (rel>=tau).sum(0)
        >=len(ov.TASKS)
    )

    idx=torch.nonzero(
        support,
        as_tuple=False,
    ).flatten()

    precap=int(idx.numel())
    cap_hit=False

    if cap is not None and idx.numel()>cap:
        cap_hit=True

        score=rel[:,idx].amin(0)

        idx=idx[
            torch.argsort(
                score,
                descending=True,
            )[:cap]
        ].sort().values

    B=(
        PB[:,idx]
        .detach()
        .cpu()
        .float()
        .contiguous()
        if idx.numel()
        else torch.empty(
            PB.shape[0],
            0,
            dtype=torch.float32,
        )
    )

    return {
        "basis":B,
        "candidate_pca_k":
            int(k),
        "precap_shared_k":
            precap,
        "shared_k":
            int(idx.numel()),
        "tau":
            float(tau),
        "cap_hit":
            bool(cap_hit),
        "indices":
            idx.detach()
            .cpu()
            .to(torch.int32),
        "relative_variance_selected":
            (
                rel[:,idx]
                .detach()
                .cpu()
                .float()
                .contiguous()
                if idx.numel()
                else torch.empty(
                    len(ov.TASKS),
                    0,
                )
            ),
    }


def open_fit(
    target,
    fold_seed: int,
    smoke_one_cell: bool,
    device,
):
    tid=target["target_id"]

    layers=[
        int(x)
        for x in target["selected_layers"]
    ]

    task_payload={}

    for task in ov.TASKS:
        c=ov.load_collection(
            tid,
            task,
        )

        if fold_seed==4242:
            folds=[
                int(x)
                for x in ov.aligned_folds(
                    task,
                    c["row_ids"],
                )
            ]
        else:
            mp=(
                NEW/
                "01_p5_alt_folds/folds/"
                "open_vocab"/
                f"seed_{fold_seed}"/
                f"{task}.jsonl"
            )

            folds=aligned_map(
                c["row_ids"],
                mp,
                "analysis_fold",
            )

        task_payload[task]=(
            c,
            folds,
        )

    old=None

    if fold_seed==4242:
        op=(
            ov.MECH/
            "bases/full"/
            tid/
            "bases.pt"
        )

        if not op.is_file():
            raise RuntimeError(
                f"missing original open basis "
                f"{op}"
            )

        old=torch.load(
            op,
            map_location="cpu",
            weights_only=False,
        )

    out={
        "format":
            "revision_p5_alt_fold_open_vocab_basis_v1",
        "regime":"open_vocab",
        "fold_seed":fold_seed,
        "target_id":tid,
        "side":target["side"],
        "model_tag":target["model_tag"],
        "quantizer":target["quantizer"],
        "condition_id":target["condition_id"],
        "rho":0.95,
        "tau_k":0.10,
        "max_shared_dim":
            "uncapped",
        "layers":{},
    }

    manifest_layers={}

    loop_layers=(
        layers[:1]
        if smoke_one_cell
        else layers
    )

    for layer in loop_layers:
        out["layers"][str(layer)]={}
        manifest_layers[str(layer)]={}

        loop_folds=(
            [0]
            if smoke_one_cell
            else range(5)
        )

        for fold in loop_folds:
            centered={}
            fit_counts={}

            for task in ov.TASKS:
                c,folds=task_payload[task]

                keep=[
                    i
                    for i,f in enumerate(folds)
                    if int(f)!=fold
                ]

                x=(
                    c["states"][layer][keep]
                    .float()
                    .contiguous()
                )

                if x.shape[0]<10:
                    raise RuntimeError(
                        f"too few open rows "
                        f"{tid} {task} "
                        f"fold={fold}"
                    )

                z=x-x.mean(0)

                centered[task]=z
                fit_counts[task]=int(z.shape[0])

            pooled,s,vh,cum=svd_pooled(
                centered,
                layer,
                fold,
                device,
            )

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
                min(k,int(vh.shape[0])),
            )

            PB=vh[:k].T.contiguous()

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

            unc=open_materialize(
                PB,
                rel,
                k,
                None,
            )

            cap48=open_materialize(
                PB,
                rel,
                k,
                48,
            )

            if unc["shared_k"]<=0:
                raise RuntimeError(
                    f"zero open shared rank "
                    f"{tid} L{layer} F{fold}"
                )

            ambient_random={}

            if target["side"]=="fp":
                d=int(PB.shape[0])
                K=int(unc["shared_k"])

                for seed in getattr(
                    ov,
                    "AMBIENT_RANDOM_SEEDS",
                    (11,23,47),
                ):
                    use_complement=(
                        K>d//2
                    )

                    qdim=int(
                        d-K
                        if use_complement
                        else K
                    )

                    Qr=ov.random_orthonormal_basis(
                        d,
                        qdim,
                        NUMERIC_SEED
                        +layer*100000
                        +fold*1000
                        +int(seed),
                    )

                    ambient_random[
                        str(seed)
                    ]={
                        "use_complement":
                            bool(use_complement),
                        "basis":
                            Qr,
                        "target_rank":
                            K,
                        "stored_rank":
                            qdim,
                    }

            overlap_unc=None
            overlap_cap48=None

            if old is not None:
                oldcell=(
                    old["layers"]
                    [str(layer)]
                    [str(fold)]
                )

                Ounc=(
                    oldcell["uncapped"]
                    ["basis"]
                    .float()
                )

                O48=(
                    oldcell["cap48"]
                    ["basis"]
                    .float()
                )

                overlap_unc=projector_overlap(
                    Ounc,
                    unc["basis"],
                )

                overlap_cap48=projector_overlap(
                    O48,
                    cap48["basis"],
                )

                if (
                    Ounc.shape!=
                    unc["basis"].shape
                    or
                    overlap_unc<0.999
                ):
                    raise RuntimeError(
                        "open uncapped 4242 "
                        "reproduction failed "
                        f"{tid} L{layer} F{fold} "
                        f"old={tuple(Ounc.shape)} "
                        f"new={tuple(unc['basis'].shape)} "
                        f"overlap={overlap_unc}"
                    )

                if (
                    O48.shape!=
                    cap48["basis"].shape
                    or
                    overlap_cap48<0.999
                ):
                    raise RuntimeError(
                        "open cap48 4242 "
                        "reproduction failed "
                        f"{tid} L{layer} F{fold} "
                        f"overlap={overlap_cap48}"
                    )

            payload={
                "uncapped":unc,
                "cap48":cap48,
                "ambient_random":
                    ambient_random,
                "candidate_variance_95":
                    float(
                        cum[k-1]
                        .detach()
                        .cpu()
                    ),
                "training_rows_by_task":
                    fit_counts,
                "baseline_4242_overlap_uncapped":
                    overlap_unc,
                "baseline_4242_overlap_cap48":
                    overlap_cap48,
            }

            out["layers"][str(layer)][
                str(fold)
            ]=payload

            manifest_layers[str(layer)][
                str(fold)
            ]={
                "candidate_k":
                    int(k),
                "uncapped":
                    int(unc["shared_k"]),
                "cap48":
                    int(cap48["shared_k"]),
                "precap":
                    int(unc["precap_shared_k"]),
                "baseline_4242_overlap_uncapped":
                    overlap_unc,
                "baseline_4242_overlap_cap48":
                    overlap_cap48,
                "training_rows_by_task":
                    fit_counts,
            }

            print(
                json.dumps({
                    "event":
                        "open_alt_basis",
                    "target":tid,
                    "fold_seed":
                        fold_seed,
                    "layer":layer,
                    "fold":fold,
                    "candidate_k":
                        int(k),
                    "uncapped":
                        int(unc["shared_k"]),
                    "cap48":
                        int(cap48["shared_k"]),
                    "baseline_unc_overlap":
                        overlap_unc,
                    "baseline_cap48_overlap":
                        overlap_cap48,
                }),
                flush=True,
            )

            del (
                pooled,s,vh,cum,
                PB,rel,rels,
                centered,
            )

            gc.collect()
            torch.cuda.empty_cache()

    return out,manifest_layers


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--regime",
        choices=[
            "fixed_choice",
            "open_vocab",
        ],
        required=True,
    )

    ap.add_argument(
        "--target-index",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--fold-seed",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--smoke-one-cell",
        action="store_true",
    )

    args=ap.parse_args()

    if (
        args.fold_seed!=4242
        and args.fold_seed not in ALT_SEEDS
    ):
        raise RuntimeError(
            f"unsupported fold seed "
            f"{args.fold_seed}"
        )

    device=torch.device("cuda:0")

    if args.regime=="fixed_choice":
        reg=rc.formal_registry()
        targets=reg["B_spectral_targets"]
    else:
        reg=ov.mechanism_registry()
        targets=reg["basis_targets"]

    if not (
        0<=args.target_index<len(targets)
    ):
        raise RuntimeError(
            "target index out of range"
        )

    target=targets[args.target_index]

    mode=(
        "smoke"
        if args.smoke_one_cell
        else "full"
    )

    outroot=(
        NEW/
        "01_p5_alt_folds/bases"/
        mode/
        args.regime/
        f"seed_{args.fold_seed}"/
        target["target_id"]
    )

    bp=outroot/"bases.pt"
    mp=outroot/"manifest.json"

    if mp.is_file():
        old=json.loads(
            mp.read_text()
        )

        if old.get("status")=="PASS":
            print(
                "P5_ALT_BASIS_REUSE_PASS=true",
                args.regime,
                args.fold_seed,
                target["target_id"],
            )
            return

        raise RuntimeError(
            f"existing non-PASS artifact "
            f"{mp}"
        )

    if args.regime=="fixed_choice":
        payload,layers=fixed_fit(
            target,
            args.fold_seed,
            args.smoke_one_cell,
            device,
        )
    else:
        payload,layers=open_fit(
            target,
            args.fold_seed,
            args.smoke_one_cell,
            device,
        )

    atomic_torch_save(
        bp,
        payload,
    )

    protocol=(
        NEW/
        "00_protocol/"
        "CURRENT_EFFECTIVE_PROTOCOL.json"
    )

    worker=Path(__file__)

    manifest={
        "status":"PASS",
        "artifact_type":
            "revision_p5_alt_fold_basis",
        "mode":mode,
        "regime":args.regime,
        "fold_seed":
            int(args.fold_seed),
        "target_index":
            int(args.target_index),
        "target_id":
            target["target_id"],
        "model_tag":
            target["model_tag"],
        "side":
            target["side"],
        "layers":
            layers,
        "basis_path":
            str(bp),
        "basis_sha256":
            sha256_file(bp),
        "worker_sha256":
            sha256_file(worker),
        "effective_protocol_path":
            str(protocol),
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

    atomic_json(
        mp,
        manifest,
    )

    print(
        "P5_ALT_BASIS_PASS=true",
        mode,
        args.regime,
        args.fold_seed,
        target["target_id"],
    )


if __name__=="__main__":
    main()
