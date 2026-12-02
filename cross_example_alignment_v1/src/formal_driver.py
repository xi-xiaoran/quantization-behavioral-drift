#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import hashlib
import json
import subprocess
import sys

import torch


ROOT=Path("/path/to/root")
WS=ROOT/"workspace"

OUT=WS/"cross_example_alignment_v1"
P2=WS/"p2_candidate_interface_v1"

PROTO=OUT/"protocol/CROSS_EXAMPLE_ALIGNMENT_PROTOCOL_v1.json"
MECH=OUT/"protocol/CANDIDATE_COORDINATE_MECHANISM_v1.json"
WORKER=OUT/"src/alignment_worker.py"

EXPECTED_PROTO=(
    "4da4ee93c2fff647bfedccfa0cdf6bcf"
    "609f03cbe283b904cab1bd926e97dc67"
)

EXPECTED_WORKER=(
    "ed16ca3849e38b3d1220a4368fa4cbad"
    "1df7e6a6329365c6fb983b453b2ee52f"
)


def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


assert sha256(PROTO)==EXPECTED_PROTO
assert sha256(WORKER)==EXPECTED_WORKER
assert MECH.is_file()

protocol=json.load(open(PROTO))

formal=OUT/"results/formal"
(formal/"fixed").mkdir(parents=True,exist_ok=True)
(formal/"p2").mkdir(parents=True,exist_ok=True)


# ==========================================================
# A. EXACT SPECTRAL FORMAL
# ==========================================================

models=protocol["models"]

for i,model in enumerate(models,1):
    out=formal/"fixed"/f"{model}.pt"

    print(
        f"[FIXED {i}/{len(models)}]",
        model,
        flush=True,
    )

    subprocess.run([
        sys.executable,
        str(WORKER),
        "--kind","fixed",
        "--model-tag",model,
        "--output",str(out),
    ],check=True)


mans=sorted(
    (P2/"fisher/full").glob("*/*/manifest.json")
)

assert len(mans)==25

for i,mp in enumerate(mans,1):
    m=json.load(open(mp))

    out=formal/"p2"/f"cell_{int(m['p2_cell_index']):02d}.pt"

    print(
        f"[P2 {i}/25]",
        m["p2_cell_index"],
        m["condition_id"],
        flush=True,
    )

    subprocess.run([
        sys.executable,
        str(WORKER),
        "--kind","p2",
        "--p2-manifest",str(mp),
        "--output",str(out),
    ],check=True)


# ==========================================================
# B. CANDIDATE-OVERLAP FORMAL
# ==========================================================

device=torch.device("cuda:0")

overlap_records=[]


def row_idx(all_ids,selected):
    p={rid:i for i,rid in enumerate(all_ids)}
    return torch.tensor(
        [p[r] for r in selected],
        dtype=torch.long,
    )


def overlap_metrics(U,C):
    U=U.float()
    nrm=U.norm(dim=1)

    assert torch.isfinite(nrm).all()
    assert torch.all(nrm>0)

    U=U/nrm[:,None]

    # unordered pair
    C=torch.sort(C.to(torch.long),dim=1).values

    U=U.to(device)
    C=C.to(device)

    G=(U@U.T).square()

    n,d=U.shape

    a=C[:,0]
    b=C[:,1]

    overlap=(
        (a[:,None]==a[None,:]).to(torch.int8)
        +(a[:,None]==b[None,:]).to(torch.int8)
        +(b[:,None]==a[None,:]).to(torch.int8)
        +(b[:,None]==b[None,:]).to(torch.int8)
    )

    tri=torch.triu(
        torch.ones(
            (n,n),
            dtype=torch.bool,
            device=device,
        ),
        diagonal=1,
    )

    out={}

    for k in [0,1,2]:
        vals=G[tri & (overlap==k)]

        out[f"overlap{k}_pair_count"]=int(vals.numel())

        if vals.numel():
            out[f"overlap{k}_mean_sqcos"]=float(
                vals.mean()
            )
            out[f"overlap{k}_median_sqcos"]=float(
                vals.median()
            )
            out[f"overlap{k}_d_times_mean"]=float(
                d*vals.mean()
            )
        else:
            out[f"overlap{k}_mean_sqcos"]=None
            out[f"overlap{k}_median_sqcos"]=None
            out[f"overlap{k}_d_times_mean"]=None

    del U,C,G,overlap,tri
    torch.cuda.empty_cache()

    return out


for ii,mp in enumerate(mans,1):
    m=json.load(open(mp))

    for pop,key in [
        ("primary","primary_selected_row_ids"),
        ("stable","stable_selected_row_ids"),
    ]:
        for task in ["lambada","triviaqa"]:

            sp=Path(m["tasks"][task]["scores_path"])

            x=torch.load(
                sp,
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )

            cm_path=(
                P2/"candidates/formal/condition_masks"/
                m["quantizer"]/
                m["condition_id"]/
                f"{task}.pt"
            )

            cm=torch.load(
                cm_path,
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )

            assert x["row_ids"]==cm["row_ids"]

            selected=protocol[
                "p2_selection"
            ][task][key]

            idx=row_idx(
                x["row_ids"],
                selected,
            )

            U=x["scores"]["2"][idx]
            C=cm["candidate_token_ids"][idx,:2]

            if pop=="stable":
                stable=~cm[
                    "natural_flip_mask"
                ].bool()

                assert torch.all(stable[idx])

            met=overlap_metrics(U,C)

            rec={
                "cell":int(m["p2_cell_index"]),
                "model":m["model_tag"],
                "quantizer":m["quantizer"],
                "condition_id":m["condition_id"],
                "population":pop,
                "task":task,
                "N":int(len(idx)),
                "hidden_dim":int(U.shape[1]),
                **met,
            }

            overlap_records.append(rec)

            print(
                "[OVERLAP]",
                rec["cell"],
                rec["model"],
                pop,
                task,
                "A0=",
                rec["overlap0_mean_sqcos"],
                "A1=",
                rec["overlap1_mean_sqcos"],
                "A2=",
                rec["overlap2_mean_sqcos"],
                flush=True,
            )


overlap_path=formal/"p2_overlap_records.json"

overlap_path.write_text(
    json.dumps(
        overlap_records,
        indent=2,
    )
)


# ==========================================================
# C. FORMAL MANIFEST
# ==========================================================

manifest={
    "status":"PASS",
    "format":"cross_example_alignment_formal_v1",
    "protocol_sha256":sha256(PROTO),
    "mechanism_protocol_sha256":sha256(MECH),
    "worker_sha256":sha256(WORKER),
    "fixed_results":[
        str(formal/"fixed"/f"{m}.pt")
        for m in models
    ],
    "p2_results":[
        str(
            formal/"p2"/
            f"cell_{int(json.load(open(mp))['p2_cell_index']):02d}.pt"
        )
        for mp in mans
    ],
    "overlap_records":str(overlap_path),
    "fixed_count":len(models),
    "p2_count":len(mans),
    "overlap_record_count":len(overlap_records),
}

manifest_path=formal/"FORMAL_MANIFEST.json"
manifest_path.write_text(json.dumps(manifest,indent=2))

print()
print("FORMAL_MANIFEST =",manifest_path)
print("FORMAL_MANIFEST_SHA256 =",sha256(manifest_path))
print("CROSS_EXAMPLE_ALIGNMENT_FORMAL_COMPLETE=true")
