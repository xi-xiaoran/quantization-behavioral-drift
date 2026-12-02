#!/usr/bin/env python3
from __future__ import annotations

import hashlib, json, os, sys
from pathlib import Path

import torch

ROOT=Path("/path/to/root")
PROJ=ROOT/"workspace"
OV=PROJ/"open_vocab_v1"
MECH=OV/"mechanism_v1"
P2=PROJ/"p2_candidate_interface_v1"

sys.path.insert(0,str(MECH/"src"))

from ov_common import load_collection

TASKS=["lambada","triviaqa","gsm8k"]
KS=[2,4,16,128]

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def save_pt(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    torch.save(x,t)
    os.replace(t,p)

def save_json(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(x,indent=2,sort_keys=True)+"\n")
    os.replace(t,p)

reg=json.load(open(P2/"registry/P2_FORMAL_REGISTRY_v1.json"))

cells=reg["cells"]
assert len(cells)==25

global_manifest={
    "format":"p2_corrected_candidate_masks_global_manifest_v1",
    "status":"RUNNING",
    "conditions":{},
    "candidate_sizes":[2,4,16,128,"full"],
    "candidate_semantics":{
        "natural_flip_C2":"{FP full-vocab winner, Q full-vocab winner}",
        "stable_C2":"{FP full-vocab winner, highest-ranked distinct token from frozen unpatched FP top128 ranking}",
        "larger_K":"append frozen unpatched FP-ranked tokens, skipping duplicates",
        "nested":True,
        "intervention_outcome_used":False
    }
}

for cell in cells:
    p2i=int(cell["p2_cell_index"])
    qz=cell["quantizer"]
    model=cell["model_tag"]
    cid=cell["condition_id"]
    fp_tid=cell["fp_target_id"]
    q_tid=cell["q_target_id"]

    side_root=P2/"candidates"/"formal"/"fp_top128"/model
    side_manifest=json.load(open(side_root/"manifest.json"))

    if side_manifest["status"]!="PASS":
        raise RuntimeError(f"FP sidecar not PASS: {model}")
    if "H200" not in str(side_manifest.get("gpu","")):
        raise RuntimeError(f"FP sidecar not H200: {model}")

    outroot=P2/"candidates"/"formal"/"condition_masks"/qz/cid

    cm={
        "format":"p2_corrected_candidate_condition_manifest_v1",
        "status":"RUNNING",
        "p2_cell_index":p2i,
        "quantizer":qz,
        "model_tag":model,
        "condition_id":cid,
        "fp_target_id":fp_tid,
        "q_target_id":q_tid,
        "tasks":{}
    }

    for task in TASKS:
        fp=load_collection(fp_tid,task)
        q=load_collection(q_tid,task)

        sp=side_root/f"{task}.pt"
        s=torch.load(sp,map_location="cpu",weights_only=False)

        rows=fp["row_ids"]

        if q["row_ids"]!=rows:
            raise RuntimeError(f"FP/Q row mismatch {cid} {task}")
        if s["row_ids"]!=rows:
            raise RuntimeError(f"sidecar row mismatch {cid} {task}")

        fp_pred=fp["behavior"]["pred_token_id"].to(torch.int64)
        q_pred=q["behavior"]["pred_token_id"].to(torch.int64)
        ranking=s["fp_top128_token_ids"].to(torch.int64)

        N=len(rows)
        if ranking.shape!=(N,128):
            raise RuntimeError(
                f"bad FP ranking shape {cid} {task}: {tuple(ranking.shape)}"
            )

        cand=torch.empty((N,128),dtype=torch.int32)
        natural=(fp_pred!=q_pred)

        stable_second=torch.full((N,),-1,dtype=torch.int64)

        for i in range(N):
            f=int(fp_pred[i])
            qq=int(q_pred[i])

            seq=[f]
            seen={f}

            if qq!=f:
                seq.append(qq)
                seen.add(qq)
            else:
                second=None
                for t in ranking[i].tolist():
                    t=int(t)
                    if t not in seen:
                        second=t
                        break
                if second is None:
                    raise RuntimeError(
                        f"no stable second candidate {cid} {task} row={i}"
                    )
                seq.append(second)
                seen.add(second)
                stable_second[i]=second

            for t in ranking[i].tolist():
                t=int(t)
                if t in seen:
                    continue
                seq.append(t)
                seen.add(t)
                if len(seq)==128:
                    break

            if len(seq)!=128:
                raise RuntimeError(
                    f"candidate fill failure {cid} {task} row={i}: {len(seq)}"
                )

            cand[i]=torch.tensor(seq,dtype=torch.int32)

        # ---------- hard invariants ----------
        if not torch.equal(cand[:,0].to(torch.int64),fp_pred):
            raise RuntimeError(f"C2 FP winner invariant failed {cid} {task}")

        flip_idx=torch.nonzero(natural,as_tuple=False).flatten()
        stable_idx=torch.nonzero(~natural,as_tuple=False).flatten()

        if len(flip_idx):
            if not torch.equal(
                cand[flip_idx,1].to(torch.int64),
                q_pred[flip_idx]
            ):
                raise RuntimeError(
                    f"natural-flip Q winner invariant failed {cid} {task}"
                )

        if len(stable_idx):
            if bool(
                (
                    cand[stable_idx,1].to(torch.int64)
                    == fp_pred[stable_idx]
                ).any()
            ):
                raise RuntimeError(
                    f"stable C2 distinctness failed {cid} {task}"
                )

        # Every row must contain 128 unique tokens.
        for i in range(N):
            if len(set(cand[i].tolist()))!=128:
                raise RuntimeError(
                    f"candidate uniqueness failed {cid} {task} row={i}"
                )

        # FP and Q full winners must lie in every K interface.
        winner_inclusion={}
        for K in KS:
            ck=cand[:,:K].to(torch.int64)

            fp_ok=bool((ck==fp_pred[:,None]).any(dim=1).all())
            q_ok=bool((ck==q_pred[:,None]).any(dim=1).all())

            winner_inclusion[str(K)]={
                "fp_full_winner_in_all_rows":fp_ok,
                "q_full_winner_in_all_rows":q_ok
            }

            if not fp_ok or not q_ok:
                raise RuntimeError(
                    f"winner inclusion failed {cid} {task} K={K}"
                )

        p=outroot/f"{task}.pt"

        payload={
            "format":"p2_corrected_nested_candidate_masks_v1",
            "p2_cell_index":p2i,
            "quantizer":qz,
            "model_tag":model,
            "condition_id":cid,
            "task":task,
            "row_ids":rows,
            "fp_full_pred":fp_pred.to(torch.int32),
            "q_full_pred":q_pred.to(torch.int32),
            "natural_flip_mask":natural,
            "candidate_token_ids":cand,
            "candidate_sizes":[2,4,16,128],
            "full_interface":"full vocabulary",
            "candidate_semantics":{
                "natural_flip_C2":"FP winner then Q winner",
                "stable_C2":"FP winner then highest-ranked distinct frozen FP token",
                "fill":"frozen unpatched FP top128 ranking, skip duplicates"
            },
            "fp_sidecar_path":str(sp),
            "fp_sidecar_sha256":sha256_file(sp)
        }

        save_pt(p,payload)

        cm["tasks"][task]={
            "rows":N,
            "natural_flips":int(natural.sum()),
            "stable_rows":int((~natural).sum()),
            "winner_inclusion":winner_inclusion,
            "path":str(p),
            "sha256":sha256_file(p)
        }

        print(
            "P2_MASK_TASK_PASS",
            f"cell={p2i}",
            qz,
            model,
            task,
            f"rows={N}",
            f"flips={int(natural.sum())}",
            flush=True
        )

    cm["status"]="PASS"
    cmp=outroot/"manifest.json"
    save_json(cmp,cm)

    global_manifest["conditions"][str(p2i)]={
        "quantizer":qz,
        "model_tag":model,
        "condition_id":cid,
        "manifest":str(cmp),
        "manifest_sha256":sha256_file(cmp)
    }

    print(
        "P2_MASK_CONDITION_PASS=true",
        f"cell={p2i}",
        f"qz={qz}",
        f"condition={cid}",
        flush=True
    )

global_manifest["status"]="PASS"
global_manifest["n_conditions"]=len(cells)
global_manifest["n_condition_task_blocks"]=len(cells)*len(TASKS)

gp=P2/"candidates"/"formal"/"condition_masks"/"GLOBAL_MANIFEST.json"
save_json(gp,global_manifest)

print("P2_ALL_MASKS_PASS=true")
print("conditions=",len(cells))
print("condition_task_blocks=",len(cells)*len(TASKS))
print("global_manifest=",gp)
print("global_manifest_sha256=",sha256_file(gp))
