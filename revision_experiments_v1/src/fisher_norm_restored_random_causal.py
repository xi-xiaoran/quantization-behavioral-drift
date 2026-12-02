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

import ov_common as ov


ROOT=Path("/path/to/root")
WS=ROOT/"workspace"
NEW=WS/"revision_experiments_v1"
MECH=WS/"open_vocab_v1/mechanism_v1"

MOD=NEW/"10_fisher_norm_restored_random"

REGISTRY=(
    NEW/"03_fisher_random/"
    "FISHER_RANDOM_CAUSAL_FORMAL_REGISTRY.tsv"
)

BASE_RANDOM_SPEC=(
    NEW/"03_fisher_random/protocol/"
    "FISHER_RANDOM_SPEC_v1.json"
)

SPEC=(
    MOD/"protocol/"
    "FISHER_NORM_RESTORED_RANDOM_SPEC_v1.json"
)

AMENDMENT=(
    MOD/"protocol/"
    "FISHER_NORM_RESTORED_RANDOM_AMENDMENT_v1.json"
)

EXEC_SPEC=(
    NEW/"00_protocol/"
    "REVISION_CAUSAL_EXECUTION_SPEC_v1.json"
)

METHODS=[
    "random_remaining_normmatch_core16",
    "random_removed_normmatch_fisher_removed",
]


def sha256_file(p):
    p=Path(p)
    h=hashlib.sha256()
    with p.open("rb") as f:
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


def fingerprint(x):
    return hashlib.sha256(
        json.dumps(
            x,
            sort_keys=True,
            separators=(",",":"),
        ).encode()
    ).hexdigest()


def registry_row(array_id):
    with REGISTRY.open(newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))

    hits=[
        r for r in rows
        if int(r["array_id"])==int(array_id)
    ]

    if len(hits)!=1:
        raise RuntimeError(
            f"registry lookup failed id={array_id}: {hits}"
        )

    return hits[0]


def norm_close(a,b):
    return abs(float(a)-float(b)) <= (
        1e-5 * max(1.0,abs(float(a)),abs(float(b)))
    )


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--array-id",type=int,required=True)
    ap.add_argument("--output-root",required=True)
    ap.add_argument("--preflight",action="store_true")
    args=ap.parse_args()

    for p in [
        REGISTRY,
        BASE_RANDOM_SPEC,
        SPEC,
        AMENDMENT,
        EXEC_SPEC,
    ]:
        if not p.is_file():
            raise RuntimeError(f"missing frozen input {p}")

    if json.load(open(BASE_RANDOM_SPEC)).get("status")!="FROZEN":
        raise RuntimeError("base Fisher-random spec not FROZEN")

    if json.load(open(SPEC)).get("status")!="FROZEN":
        raise RuntimeError("norm-restored spec not FROZEN")

    if json.load(open(AMENDMENT)).get("status")!="FROZEN":
        raise RuntimeError("norm-restored amendment not FROZEN")

    row=registry_row(args.array_id)

    if row.get("control")!="random":
        raise RuntimeError(
            f"expected random registry row, got {row}"
        )

    ci=int(row["cell_index"])

    reg=ov.mechanism_registry()
    cell=reg["cells"][ci]

    qz=cell["quantizer"]
    cid=cell["condition_id"]
    model=cell["model_tag"]
    layer=int(cell["layer"])
    fp_tid=cell["fp_target_id"]
    q_tid=cell["q_target_id"]

    if int(cell["depth_index"])!=2:
        raise RuntimeError(
            f"must use final sampled layer: {cell}"
        )

    for key,got in [
        ("quantizer",qz),
        ("condition_id",cid),
        ("model_tag",model),
    ]:
        if str(row[key])!=str(got):
            raise RuntimeError(
                f"registry/cell mismatch {key}: "
                f"{row[key]} vs {got}"
            )

    if int(row["layer"])!=layer:
        raise RuntimeError("registry/cell layer mismatch")

    shared_path=(
        MECH/"bases/full"/fp_tid/"bases.pt"
    )
    shared_manifest=shared_path.parent/"manifest.json"

    if json.load(open(shared_manifest)).get("status")!="PASS":
        raise RuntimeError("shared basis not PASS")

    fisher_path=(
        MECH/"fisher/full"/model/"fisher_bases.pt"
    )
    fisher_manifest=fisher_path.parent/"manifest.json"

    if json.load(open(fisher_manifest)).get("status")!="PASS":
        raise RuntimeError("baseline Fisher not PASS")

    formal_A_root=(
        MECH/"A/full"/qz/cid/f"layer_{layer}"
    )
    formal_A_manifest=formal_A_root/"manifest.json"

    if (
        not formal_A_manifest.is_file()
        or json.load(open(formal_A_manifest)).get("status")!="PASS"
    ):
        raise RuntimeError("Formal-A baseline not PASS")

    random_assets={}

    for task in ov.TASKS:
        p=(
            NEW/"03_fisher_random/random_bases/full"/
            model/task/"random_bases.pt"
        )
        m=p.parent/"manifest.json"

        if (
            not p.is_file()
            or not m.is_file()
            or json.load(open(m)).get("status")!="PASS"
        ):
            raise RuntimeError(
                f"random basis not PASS model={model} task={task}"
            )

        random_assets[task]={
            "path":str(p),
            "sha256":sha256_file(p),
            "manifest_sha256":sha256_file(m),
        }

    prov={
        "array_id":int(args.array_id),
        "cell_index":ci,
        "quantizer":qz,
        "condition_id":cid,
        "model_tag":model,
        "layer":layer,
        "shared_basis_sha256":sha256_file(shared_path),
        "fisher_basis_sha256":sha256_file(fisher_path),
        "formal_A_manifest_sha256":
            sha256_file(formal_A_manifest),
        "random_assets":random_assets,
        "registry_sha256":sha256_file(REGISTRY),
        "base_random_spec_sha256":
            sha256_file(BASE_RANDOM_SPEC),
        "norm_restored_spec_sha256":
            sha256_file(SPEC),
        "norm_restored_amendment_sha256":
            sha256_file(AMENDMENT),
        "execution_spec_sha256":
            sha256_file(EXEC_SPEC),
        "worker_sha256":
            sha256_file(Path(__file__).resolve()),
        "methods":METHODS,
    }

    infp=fingerprint(prov)

    out=(
        Path(args.output_root)/
        qz/cid/f"layer_{layer}"
    )
    mp=out/"manifest.json"

    if mp.is_file():
        old=json.load(open(mp))

        if (
            old.get("status")=="PASS"
            and old.get("input_fingerprint")==infp
        ):
            print(
                "FISHER_NORM_RESTORED_REUSE_PASS=true",
                args.array_id,
            )
            return

        raise RuntimeError(
            f"existing non-reusable artifact {mp}"
        )

    if args.preflight:
        print(json.dumps({
            "status":"PREFLIGHT_PASS",
            **prov,
            "input_fingerprint":infp,
        },indent=2))
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    gpu=torch.cuda.get_device_name(0)

    if "H200" not in gpu:
        raise RuntimeError(
            f"formal comparator requires H200, got {gpu}"
        )

    contract=ov.mechanism_contract()

    if int(contract["execution"]["A_row_batch"])!=8:
        raise RuntimeError("unexpected Formal-A row batch")

    if int(contract["execution"]["A_method_batch"])!=1:
        raise RuntimeError("unexpected Formal-A method batch")

    shared=torch.load(
        shared_path,
        map_location="cpu",
        weights_only=False,
    )

    fisher=torch.load(
        fisher_path,
        map_location="cpu",
        weights_only=False,
    )

    qreg=ov.get_quant_registry(qz)
    causal,pipe=ov.load_quant_modules(qz)
    target=ov.get_causal_target(
        qreg,cid,layer
    )

    fp_model,q_model,tok,_me,_=causal.load_models(
        qreg,target
    )

    fp_model.eval()
    q_model.eval()
    fp_model.config.use_cache=False
    q_model.config.use_cache=False

    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError("no pad/eos")
        tok.pad_token=tok.eos_token

    pad_id=int(tok.pad_token_id)

    running={
        "status":"RUNNING",
        "artifact":
            "fisher_norm_restored_random_causal_v1",
        "methods":METHODS,
        **prov,
        "input_fingerprint":infp,
        "gpu":gpu,
        "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id":
            os.environ.get("SLURM_ARRAY_TASK_ID"),
    }

    save_json(mp,running)

    task_manifest={}

    try:
        for task in ov.TASKS:
            fc=ov.load_collection(fp_tid,task)
            qc=ov.load_collection(q_tid,task)

            if fc["row_ids"]!=qc["row_ids"]:
                raise RuntimeError(
                    f"collection row mismatch {task}"
                )

            folds=ov.aligned_folds(
                task,fc["row_ids"]
            )

            tc=ov.load_token_cache(model,task)

            if tc["row_ids"]!=fc["row_ids"]:
                raise RuntimeError(
                    f"token cache row mismatch {task}"
                )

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

            flips=np.nonzero(
                fp_pred!=q_pred
            )[0].astype(np.int64)

            fps=fc["states"][layer].float()
            qs=qc["states"][layer].float()

            if len(flips):
                ov.assert_zero_patch_baseline(
                    q_model,
                    pipe,
                    tc["token_lists"],
                    flips.tolist(),
                    layer,
                    pad_id,
                    int(fps.shape[1]),
                    q_pred,
                    8,
                    (
                        "fisher norm-restored random "
                        f"{cid} {task} Q"
                    ),
                )

                ov.assert_zero_patch_baseline(
                    fp_model,
                    pipe,
                    tc["token_lists"],
                    flips.tolist(),
                    layer,
                    pad_id,
                    int(fps.shape[1]),
                    fp_pred,
                    8,
                    (
                        "fisher norm-restored random "
                        f"{cid} {task} FP"
                    ),
                )

            random_path=Path(
                random_assets[task]["path"]
            )

            random_obj=torch.load(
                random_path,
                map_location="cpu",
                weights_only=False,
            )

            rows=[]
            patch_meta=[]

            for idx in flips:
                f=int(folds[int(idx)])

                B=(
                    shared["layers"][str(layer)]
                    [str(f)]["uncapped"]["basis"]
                    .float()
                )

                if B.shape[1] < 16:
                    raise RuntimeError(
                        f"shared rank <16 fold={f}"
                    )

                delta=(
                    fps[int(idx)]-
                    qs[int(idx)]
                ).float()

                core=ov.projection(
                    delta,B[:,:16]
                ).float()

                F=(
                    fisher["layers"][str(layer)]
                    [str(f)]["basis"]
                    .float()
                )

                fisher_rank=int(
                    fisher["layers"][str(layer)]
                    [str(f)]["fisher95_rank"]
                )

                if int(F.shape[1])!=fisher_rank:
                    raise RuntimeError(
                        "Fisher rank/basis-width mismatch"
                    )

                fisher_removed=ov.projection(
                    core,F
                ).float()

                fisher_remaining=(
                    core-fisher_removed
                ).float()

                z=random_obj["folds"][str(f)]

                if (
                    int(z["target_random_rank"])
                    != fisher_rank
                ):
                    raise RuntimeError(
                        f"random/Fisher rank mismatch "
                        f"task={task} fold={f}"
                    )

                R=z["basis"].float()

                if bool(z["use_complement"]):
                    random_removed=(
                        core-
                        ov.projection(core,R)
                    ).float()
                else:
                    random_removed=(
                        ov.projection(core,R)
                    ).float()

                random_remaining=(
                    core-random_removed
                ).float()

                core_norm=float(core.norm())
                fisher_removed_norm=float(
                    fisher_removed.norm()
                )
                fisher_remaining_norm=float(
                    fisher_remaining.norm()
                )
                random_removed_norm=float(
                    random_removed.norm()
                )
                random_remaining_norm=float(
                    random_remaining.norm()
                )

                # PRIMARY:
                # exact operator-matched analogue of
                # quant_core_r16_minus_fisher95_normmatch.
                primary=ov.match_norm(
                    random_remaining,
                    core_norm,
                ).float()

                # SECONDARY DIAGNOSTIC:
                # match magnitude of the removed random
                # component to the Fisher-removed component.
                removed_nm=ov.match_norm(
                    random_removed,
                    fisher_removed_norm,
                ).float()

                secondary=(
                    core-removed_nm
                ).float()

                primary_norm=float(primary.norm())
                removed_nm_norm=float(
                    removed_nm.norm()
                )

                if core_norm>1e-10:
                    if random_remaining_norm<=1e-12:
                        raise RuntimeError(
                            "degenerate random remaining "
                            f"task={task} fold={f}"
                        )

                    if not norm_close(
                        primary_norm,
                        core_norm,
                    ):
                        raise RuntimeError(
                            "primary norm-match failed "
                            f"{primary_norm} vs {core_norm}"
                        )

                if fisher_removed_norm>1e-10:
                    if random_removed_norm<=1e-12:
                        raise RuntimeError(
                            "degenerate random removed "
                            f"task={task} fold={f}"
                        )

                    if not norm_close(
                        removed_nm_norm,
                        fisher_removed_norm,
                    ):
                        raise RuntimeError(
                            "removed norm-match failed "
                            f"{removed_nm_norm} vs "
                            f"{fisher_removed_norm}"
                        )

                rows.append(
                    torch.stack(
                        [primary,secondary],
                        dim=0,
                    )
                )

                patch_meta.append({
                    "fold":f,
                    "core16_norm":core_norm,

                    "fisher_removed_norm":
                        fisher_removed_norm,
                    "fisher_remaining_norm":
                        fisher_remaining_norm,

                    "random_removed_norm":
                        random_removed_norm,
                    "random_remaining_norm":
                        random_remaining_norm,

                    "primary_target_core16_norm":
                        core_norm,
                    "primary_patch_norm":
                        primary_norm,
                    "primary_scale":
                        (
                            0.0
                            if random_remaining_norm<=1e-12
                            else core_norm/random_remaining_norm
                        ),

                    "secondary_target_fisher_removed_norm":
                        fisher_removed_norm,
                    "secondary_removed_matched_norm":
                        removed_nm_norm,
                    "secondary_removed_scale":
                        (
                            0.0
                            if random_removed_norm<=1e-12
                            else
                            fisher_removed_norm/random_removed_norm
                        ),
                    "secondary_remaining_patch_norm":
                        float(secondary.norm()),

                    "target_random_rank":
                        int(z["target_random_rank"]),
                    "stored_random_rank":
                        int(z["stored_rank"]),
                    "use_complement":
                        bool(z["use_complement"]),
                    "fisher95_rank":
                        fisher_rank,
                })

            if rows:
                P=torch.stack(rows,dim=0)

                if (
                    P.ndim!=3
                    or P.shape[1]!=len(METHODS)
                ):
                    raise RuntimeError(
                        f"patch shape drift {tuple(P.shape)}"
                    )

                qout=ov.run_o1_aligned_patch_subset(
                    q_model,
                    pipe,
                    tc["token_lists"],
                    flips.tolist(),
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
                    flips.tolist(),
                    layer,
                    -P,
                    pad_id,
                    source_batch_size=8,
                    method_batch=1,
                )

            else:
                P=torch.empty(
                    (
                        0,
                        len(METHODS),
                        int(fps.shape[1]),
                    ),
                    dtype=torch.float32,
                )

                qout=torch.empty(
                    (0,len(METHODS)),
                    dtype=torch.int32,
                )
                fout=torch.empty_like(qout)

            if tuple(qout.shape)!=(len(flips),2):
                raise RuntimeError(
                    f"Q output shape mismatch {qout.shape}"
                )

            if tuple(fout.shape)!=(len(flips),2):
                raise RuntimeError(
                    f"FP output shape mismatch {fout.shape}"
                )

            formal_A_task=(
                formal_A_root/task/"causal.pt"
            )

            if not formal_A_task.is_file():
                raise RuntimeError(
                    f"Formal-A task baseline missing "
                    f"{formal_A_task}"
                )

            payload={
                "format":
                    "fisher_norm_restored_random_causal_v1",
                "quantizer":qz,
                "condition_id":cid,
                "model_tag":model,
                "layer":layer,
                "task":task,
                "all_row_ids":fc["row_ids"],
                "analysis_folds":folds,
                "fp_pred":torch.from_numpy(
                    fp_pred.astype(np.int32)
                ),
                "q_pred":torch.from_numpy(
                    q_pred.astype(np.int32)
                ),
                "flip_row_indices":
                    torch.from_numpy(flips),
                "all_natural_flip_count":
                    int(len(flips)),
                "method_names":METHODS,
                "q_patched_pred":qout,
                "fp_patched_pred":fout,
                "patch_meta":patch_meta,
                "formal_A_baseline_path":
                    str(formal_A_task),
                "formal_A_baseline_sha256":
                    sha256_file(formal_A_task),
                "random_basis_path":
                    str(random_path),
                "random_basis_sha256":
                    sha256_file(random_path),
            }

            p=out/task/"causal.pt"
            save_torch(p,payload)

            task_manifest[task]={
                "rows_total":len(fp_pred),
                "natural_flips_total":
                    int(len(flips)),
                "causal_flips":
                    int(len(flips)),
                "methods":
                    METHODS,
                "zero_patch_q_mismatches":0,
                "zero_patch_fp_mismatches":0,
                "path":str(p),
                "sha256":sha256_file(p),
            }

            print(json.dumps({
                "event":
                    "fisher_norm_restored_task",
                "condition_id":cid,
                "task":task,
                "natural_flips":int(len(flips)),
                "methods":METHODS,
                "path":str(p),
            }),flush=True)

            del (
                P,
                qout,
                fout,
                payload,
                random_obj,
                fps,
                qs,
                fc,
                qc,
            )

            gc.collect()
            torch.cuda.empty_cache()

    finally:
        del q_model,fp_model
        gc.collect()
        torch.cuda.empty_cache()

    manifest={
        "status":"PASS",
        "artifact":
            "fisher_norm_restored_random_causal_v1",
        "methods":METHODS,
        "primary_method":METHODS[0],
        "secondary_method":METHODS[1],
        "primary_reference_method":
            "quant_core_r16_minus_fisher95_normmatch",
        "tasks":task_manifest,
        **prov,
        "input_fingerprint":infp,
        "gpu":gpu,
        "slurm_job_id":
            os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id":
            os.environ.get("SLURM_ARRAY_TASK_ID"),
    }

    save_json(mp,manifest)

    print(
        "FISHER_NORM_RESTORED_CAUSAL_PASS=true",
        args.array_id,
        qz,
        model,
    )


if __name__=="__main__":
    main()
