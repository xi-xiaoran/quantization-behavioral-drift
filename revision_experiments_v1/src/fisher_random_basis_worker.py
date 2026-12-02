#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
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


TASKS=list(ov.TASKS)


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


def random_basis(
    d,
    qdim,
    seed,
    device,
):
    if qdim==0:
        return torch.empty(
            d,
            0,
            dtype=torch.float32,
        )

    g=torch.Generator(device=device)
    g.manual_seed(int(seed))

    A=torch.randn(
        d,
        qdim,
        generator=g,
        device=device,
        dtype=torch.float32,
    )

    Q=torch.linalg.qr(
        A,
        mode="reduced",
    ).Q

    err=float(
        (
            Q.T@Q
            -
            torch.eye(
                qdim,
                device=device,
                dtype=torch.float32,
            )
        ).abs().max()
    )

    if err>2e-4:
        raise RuntimeError(
            f"orthonormality failure: {err}"
        )

    return Q.detach().cpu().float().contiguous()


def main():

    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--model-index",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--task-index",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--mode",
        choices=["smoke","full"],
        required=True,
    )

    ap.add_argument(
        "--smoke-one-fold",
        action="store_true",
    )

    args=ap.parse_args()

    reg=ov.mechanism_registry()

    models=reg["models"]

    if not (
        0<=args.model_index<len(models)
    ):
        raise RuntimeError(
            "model index out of range"
        )

    if not (
        0<=args.task_index<len(TASKS)
    ):
        raise RuntimeError(
            "task index out of range"
        )

    mm=models[args.model_index]

    model=mm["model_tag"]
    layer=int(mm["selected_layers"][-1])
    task=TASKS[args.task_index]

    fisher_root=(
        ov.MECH/
        "fisher/full"/
        model
    )

    fm=fisher_root/"manifest.json"
    fb=fisher_root/"fisher_bases.pt"

    if not fm.is_file() or not fb.is_file():
        raise RuntimeError(
            f"missing formal Fisher artifact "
            f"{model}"
        )

    fmanifest=ov.load_json(fm)

    if fmanifest.get("status")!="PASS":
        raise RuntimeError(
            f"Fisher artifact not PASS {model}"
        )

    fisher=torch.load(
        fb,
        map_location="cpu",
        weights_only=False,
    )

    outroot=(
        NEW/
        "03_fisher_random/random_bases"/
        args.mode/
        model/
        task
    )

    bp=outroot/"random_bases.pt"
    mp=outroot/"manifest.json"

    if mp.is_file():

        old=json.loads(mp.read_text())

        if old.get("status")=="PASS":
            print(
                "FISHER_RANDOM_BASIS_REUSE_PASS=true",
                args.mode,
                model,
                task,
            )
            return

        raise RuntimeError(
            f"existing non-PASS artifact "
            f"{mp}"
        )

    device=torch.device("cuda:0")

    folds=(
        [0]
        if args.smoke_one_fold
        else list(range(5))
    )

    payload={
        "format":
            "revision_fisher_rankmatched_random_basis_v1",
        "model_tag":model,
        "task":task,
        "layer":layer,
        "folds":{},
    }

    manifest_folds={}

    for fold in folds:

        F=(
            fisher["layers"]
            [str(layer)]
            [str(fold)]
            ["basis"]
            .float()
        )

        d=int(F.shape[0])
        k=int(F.shape[1])

        expected_k=int(
            fisher["layers"]
            [str(layer)]
            [str(fold)]
            ["fisher95_rank"]
        )

        if k!=expected_k:
            raise RuntimeError(
                f"Fisher rank/schema drift "
                f"{model} L{layer} F{fold}: "
                f"{k} != {expected_k}"
            )

        if not (0<k<=d):
            raise RuntimeError(
                f"invalid Fisher rank k={k} d={d}"
            )

        use_complement=bool(
            k>d//2
        )

        stored_rank=int(
            d-k
            if use_complement
            else k
        )

        key=(
            f"fisher_random|{model}|"
            f"{task}|{layer}|{fold}"
        )

        seed=int(
            ov.stable_hash(key)
            % (2**63-1)
        )

        Q=random_basis(
            d,
            stored_rank,
            seed,
            device,
        )

        payload["folds"][str(fold)]={
            "target_random_rank":k,
            "ambient_dim":d,
            "use_complement":
                use_complement,
            "stored_rank":
                stored_rank,
            "basis":Q,
            "seed_key":key,
            "seed":seed,
            "matched_fisher_basis_path":
                str(fb),
            "matched_fisher_basis_sha256":
                sha256_file(fb),
        }

        manifest_folds[str(fold)]={
            "target_random_rank":k,
            "ambient_dim":d,
            "use_complement":
                use_complement,
            "stored_rank":
                stored_rank,
            "seed_key":key,
            "seed":seed,
        }

        print(
            json.dumps({
                "event":
                    "fisher_random_basis",
                "model":model,
                "task":task,
                "layer":layer,
                "fold":fold,
                "fisher95_rank":k,
                "ambient_dim":d,
                "use_complement":
                    use_complement,
                "stored_rank":
                    stored_rank,
                "seed":seed,
            }),
            flush=True,
        )

        del F,Q
        gc.collect()
        torch.cuda.empty_cache()

    save_torch(
        bp,
        payload,
    )

    spec=(
        NEW/
        "03_fisher_random/protocol/"
        "FISHER_RANDOM_SPEC_v1.json"
    )

    protocol=(
        NEW/
        "00_protocol/"
        "CURRENT_EFFECTIVE_PROTOCOL.json"
    )

    manifest={
        "status":"PASS",
        "artifact_type":
            "fisher_rankmatched_random_basis",
        "mode":args.mode,
        "model_index":
            args.model_index,
        "task_index":
            args.task_index,
        "model_tag":model,
        "task":task,
        "layer":layer,
        "folds":manifest_folds,
        "basis_path":str(bp),
        "basis_sha256":
            sha256_file(bp),
        "source_fisher_basis_path":
            str(fb),
        "source_fisher_basis_sha256":
            sha256_file(fb),
        "spec_sha256":
            sha256_file(spec),
        "effective_protocol_sha256":
            sha256_file(protocol),
        "worker_sha256":
            sha256_file(Path(__file__)),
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
        "FISHER_RANDOM_BASIS_PASS=true",
        args.mode,
        model,
        task,
    )


if __name__=="__main__":
    main()
