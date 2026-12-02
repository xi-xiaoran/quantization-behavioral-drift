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

EXEC_SPEC=NEW/"00_protocol/REVISION_CAUSAL_EXECUTION_SPEC_v1.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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


def fingerprint(x):
    return hashlib.sha256(
        json.dumps(x,sort_keys=True,separators=(",",":")).encode()
    ).hexdigest()


def resolve(module,array_id):
    if module=="fisher_random":
        rp=NEW/"03_fisher_random/FISHER_RANDOM_CAUSAL_FORMAL_REGISTRY.tsv"
    else:
        rp=NEW/"04_fisher_mc_seed/FISHER_MC_CAUSAL_FORMAL_REGISTRY.tsv"

    return registry_row(rp,array_id),rp


def output_root(module,control,qz,cid,layer):
    if module=="fisher_random":
        return (
            NEW/"03_fisher_random/causal/full"/
            qz/cid/f"layer_{layer}"
        )

    return (
        NEW/"04_fisher_mc_seed/causal/full"/control/
        qz/cid/f"layer_{layer}"
    )


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument(
        "--module",
        choices=["fisher_random","fisher_mc"],
        required=True,
    )
    ap.add_argument("--array-id",type=int,required=True)
    ap.add_argument("--preflight",action="store_true")
    args=ap.parse_args()

    row,rp=resolve(args.module,args.array_id)

    ci=int(row["cell_index"])
    control=row["control"]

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
            f"Fisher control must use final sampled layer: {cell}"
        )

    if (
        qz!=row["quantizer"]
        or cid!=row["condition_id"]
        or model!=row["model_tag"]
        or layer!=int(row["layer"])
    ):
        raise RuntimeError("Fisher registry/cell drift")

    shared_path=MECH/"bases/full"/fp_tid/"bases.pt"
    shared_manifest=MECH/"bases/full"/fp_tid/"manifest.json"

    if json.load(open(shared_manifest)).get("status")!="PASS":
        raise RuntimeError("baseline shared basis not PASS")

    shared=torch.load(
        shared_path,
        map_location="cpu",
        weights_only=False,
    )

    original_fisher_path=MECH/"fisher/full"/model/"fisher_bases.pt"
    original_fisher_manifest=MECH/"fisher/full"/model/"manifest.json"

    if json.load(open(original_fisher_manifest)).get("status")!="PASS":
        raise RuntimeError("baseline Fisher not PASS")

    original_fisher=torch.load(
        original_fisher_path,
        map_location="cpu",
        weights_only=False,
    )

    formal_A_manifest=MECH/"A/full"/qz/cid/f"layer_{layer}"/"manifest.json"
    if not formal_A_manifest.is_file():
        raise RuntimeError(f"Formal-A baseline missing {formal_A_manifest}")

    fam=json.load(open(formal_A_manifest))
    if fam.get("status")!="PASS":
        raise RuntimeError("Formal-A baseline not PASS")

    if args.module=="fisher_mc":
        fisher_path=(
            NEW/"04_fisher_mc_seed/fisher/full"/control/
            model/"fisher_bases.pt"
        )
        fisher_manifest=(
            NEW/"04_fisher_mc_seed/fisher/full"/control/
            model/"manifest.json"
        )

        if json.load(open(fisher_manifest)).get("status")!="PASS":
            raise RuntimeError(f"{control} Fisher not PASS")

        draw_fisher=torch.load(
            fisher_path,
            map_location="cpu",
            weights_only=False,
        )

        task_asset_meta={}
        extra_input={
            "fisher_path":str(fisher_path),
            "fisher_sha256":sha(fisher_path),
        }

    else:
        draw_fisher=None
        task_asset_meta={}

        for task in ov.TASKS:
            p=(
                NEW/"03_fisher_random/random_bases/full"/
                model/task/"random_bases.pt"
            )
            m=p.parent/"manifest.json"

            if json.load(open(m)).get("status")!="PASS":
                raise RuntimeError(f"random basis not PASS {model} {task}")

            task_asset_meta[task]={
                "path":str(p),
                "sha256":sha(p),
            }

        extra_input={
            "random_task_assets":task_asset_meta,
        }

    prov={
        "module":args.module,
        "control":control,
        "shared_basis_sha256":sha(shared_path),
        "original_fisher_sha256":sha(original_fisher_path),
        "formal_A_manifest_sha256":sha(formal_A_manifest),
        **extra_input,
        "worker_sha256":sha(Path(__file__).resolve()),
        "execution_spec_sha256":sha(EXEC_SPEC),
        "registry_sha256":sha(rp),
    }

    infp=fingerprint(prov)

    out=output_root(
        args.module,
        control,
        qz,
        cid,
        layer,
    )
    mp=out/"manifest.json"

    if mp.is_file():
        old=json.load(open(mp))
        if old.get("status")=="PASS" and old.get("input_fingerprint")==infp:
            print(
                "REVISION_FISHER_CAUSAL_REUSE_PASS=true",
                args.module,
                control,
                args.array_id,
            )
            return
        raise RuntimeError(f"existing non-reusable artifact {mp}")

    if args.preflight:
        print(json.dumps({
            "status":"PREFLIGHT_PASS",
            "module":args.module,
            "control":control,
            "array_id":args.array_id,
            "quantizer":qz,
            "condition_id":cid,
            "model_tag":model,
            "layer":layer,
            "input_fingerprint":infp,
        },indent=2))
        return

    contract=ov.mechanism_contract()

    if int(contract["execution"]["A_row_batch"])!=8:
        raise RuntimeError("unexpected Formal-A row batch")
    if int(contract["execution"]["A_method_batch"])!=1:
        raise RuntimeError("unexpected Formal-A method batch")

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

    try:
        for task in ov.TASKS:
            fc=ov.load_collection(fp_tid,task)
            qc=ov.load_collection(q_tid,task)

            if fc["row_ids"]!=qc["row_ids"]:
                raise RuntimeError(f"row mismatch {task}")

            folds=ov.aligned_folds(task,fc["row_ids"])

            tc=ov.load_token_cache(model,task)
            if tc["row_ids"]!=fc["row_ids"]:
                raise RuntimeError(f"token-cache mismatch {task}")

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

            flips=np.nonzero(fp_pred!=q_pred)[0].astype(np.int64)

            fps=fc["states"][layer].float()
            qs=qc["states"][layer].float()

            # Preserve Formal-A zero-patch semantics on the exact causal population.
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
                    f"revision Fisher {args.module} {control} {cid} {task} Q",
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
                    f"revision Fisher {args.module} {control} {cid} {task} FP",
                )

            if args.module=="fisher_random":
                rp_task=Path(task_asset_meta[task]["path"])
                random_obj=torch.load(
                    rp_task,
                    map_location="cpu",
                    weights_only=False,
                )
            else:
                random_obj=None

            patches=[]
            patch_meta=[]

            for idx in flips:
                f=int(folds[int(idx)])

                B=(
                    shared["layers"][str(layer)][str(f)]
                    ["uncapped"]["basis"].float()
                )

                if B.shape[1] < 16:
                    raise RuntimeError(
                        f"shared rank <16 {model} {layer} fold={f}"
                    )

                delta=(fps[int(idx)]-qs[int(idx)]).float()
                core=ov.projection(delta,B[:,:16]).float()

                baseline_F=(
                    original_fisher["layers"][str(layer)][str(f)]
                )
                baseline_rank=int(baseline_F["fisher95_rank"])

                if args.module=="fisher_random":
                    z=random_obj["folds"][str(f)]

                    if int(z["target_random_rank"])!=baseline_rank:
                        raise RuntimeError(
                            f"random/Fisher rank mismatch "
                            f"{model} {task} fold={f}"
                        )

                    R=z["basis"].float()

                    if bool(z["use_complement"]):
                        removed=core-ov.projection(core,R)
                    else:
                        removed=ov.projection(core,R)

                    patch=core-removed

                    meta={
                        "fold":f,
                        "core16_norm":float(core.norm()),
                        "removed_random_norm":float(removed.norm()),
                        "remaining_norm":float(patch.norm()),
                        "target_random_rank":
                            int(z["target_random_rank"]),
                        "stored_random_rank":
                            int(z["stored_rank"]),
                        "use_complement":
                            bool(z["use_complement"]),
                        "baseline_fisher95_rank":
                            baseline_rank,
                    }

                else:
                    z=(
                        draw_fisher["layers"][str(layer)][str(f)]
                    )
                    F=z["basis"].float()

                    removed=ov.projection(core,F)
                    patch=core-removed

                    meta={
                        "fold":f,
                        "core16_norm":float(core.norm()),
                        "removed_fisher_norm":float(removed.norm()),
                        "remaining_norm":float(patch.norm()),
                        "fisher95_rank":
                            int(z["fisher95_rank"]),
                        "baseline_mc0_fisher95_rank":
                            baseline_rank,
                    }

                patches.append(patch.float())
                patch_meta.append(meta)

            if patches:
                P=torch.stack(patches,0).unsqueeze(1)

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
                    (0,1,fps.shape[1]),
                    dtype=torch.float32,
                )
                qout=torch.empty((0,1),dtype=torch.int32)
                fout=torch.empty_like(qout)

            if args.module=="fisher_random":
                method="quant_core_r16_minus_random_rankmatched"
            else:
                method=f"quant_core_r16_minus_fisher95_{control}"

            # Pairing gate against existing Formal-A population.
            A_task_path=Path(fam["tasks"][task]["path"])
            A=torch.load(
                A_task_path,
                map_location="cpu",
                weights_only=False,
            )

            if not torch.equal(
                A["flip_row_indices"].to(torch.int64),
                torch.from_numpy(flips).to(torch.int64),
            ):
                raise RuntimeError(
                    f"Formal-A flip population mismatch {task}"
                )

            if (
                "quant_core_r16" not in A["method_names"]
                or
                "quant_core_r16_minus_fisher95"
                not in A["method_names"]
            ):
                raise RuntimeError(
                    f"Formal-A required methods missing {task}"
                )

            payload={
                "format":"revision_fisher_control_causal_v1",
                "module":args.module,
                "control":control,
                "quantizer":qz,
                "condition_id":cid,
                "model_tag":model,
                "layer":layer,
                "task":task,
                "all_row_ids":fc["row_ids"],
                "analysis_folds":folds,
                "fp_pred":torch.from_numpy(fp_pred.astype(np.int32)),
                "q_pred":torch.from_numpy(q_pred.astype(np.int32)),
                "flip_row_indices":torch.from_numpy(flips),
                "all_natural_flip_count":
                    int((fp_pred!=q_pred).sum()),
                "method_names":[method],
                "q_patched_pred":qout,
                "fp_patched_pred":fout,
                "patch_meta":patch_meta,
                "formal_A_baseline_path":str(A_task_path),
                "formal_A_baseline_sha256":sha(A_task_path),
            }

            pp=out/task/"causal.pt"
            save_torch(pp,payload)

            task_manifest[task]={
                "rows_total":len(fp_pred),
                "natural_flips_total":
                    int((fp_pred!=q_pred).sum()),
                "causal_flips":len(flips),
                "zero_patch_q_mismatches":0,
                "zero_patch_fp_mismatches":0,
                "path":str(pp),
                "sha256":sha(pp),
            }

            print(json.dumps({
                "event":"revision_fisher_task",
                "module":args.module,
                "control":control,
                "array_id":args.array_id,
                "task":task,
                **task_manifest[task],
            }),flush=True)

            del payload,P,qout,fout,fps,qs,fc,qc,A
            gc.collect()
            torch.cuda.empty_cache()

    finally:
        del q_model,fp_model
        gc.collect()
        torch.cuda.empty_cache()

    manifest={
        "status":"PASS",
        "artifact_type":"revision_fisher_control_causal",
        "module":args.module,
        "control":control,
        "array_id":args.array_id,
        "cell_index":ci,
        "quantizer":qz,
        "condition_id":cid,
        "model_tag":model,
        "layer":layer,
        "depth_index":2,
        "core_rank":16,
        "tasks":task_manifest,
        "shared_basis_path":str(shared_path),
        "shared_basis_sha256":sha(shared_path),
        "original_fisher_path":str(original_fisher_path),
        "original_fisher_sha256":sha(original_fisher_path),
        "formal_A_manifest_path":str(formal_A_manifest),
        "formal_A_manifest_sha256":sha(formal_A_manifest),
        **extra_input,
        "input_fingerprint":infp,
        "worker_sha256":prov["worker_sha256"],
        "execution_spec_sha256":prov["execution_spec_sha256"],
        "registry_sha256":prov["registry_sha256"],
        "gpu":torch.cuda.get_device_name(0),
        "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id":os.environ.get("SLURM_ARRAY_TASK_ID"),
    }

    save_json(mp,manifest)

    print(
        "REVISION_FISHER_CONTROL_CAUSAL_PASS=true",
        args.module,
        control,
        args.array_id,
    )


if __name__=="__main__":
    main()
