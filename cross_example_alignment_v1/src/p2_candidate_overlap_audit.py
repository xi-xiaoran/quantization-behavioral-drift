#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import json
import torch

ROOT=Path("/path/to/root")
WS=ROOT/"workspace"

P2=WS/"p2_candidate_interface_v1"
CEA=WS/"cross_example_alignment_v1"

PROTO=CEA/"protocol/CROSS_EXAMPLE_ALIGNMENT_PROTOCOL_v1.json"

protocol=json.load(open(PROTO))

mp=(
    P2/"fisher/full/gptq/"
    "gptq-w4a16-g128__llama31_8b_instruct__calib-c4_v1/"
    "manifest.json"
)

m=json.load(open(mp))

device=torch.device("cuda:0")

def summarize(task,pop,key):
    sp=Path(m["tasks"][task]["scores_path"])

    x=torch.load(
        sp,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )

    cm_path=(
        P2/"candidates/formal/condition_masks"/
        m["quantizer"]/m["condition_id"]/f"{task}.pt"
    )

    cm=torch.load(
        cm_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )

    assert x["row_ids"]==cm["row_ids"]

    selected=protocol["p2_selection"][task][key]

    pos={rid:i for i,rid in enumerate(x["row_ids"])}
    idx=torch.tensor(
        [pos[r] for r in selected],
        dtype=torch.long,
    )

    U=x["scores"]["2"][idx].float()
    U=U/U.norm(dim=1,keepdim=True)

    C=cm["candidate_token_ids"][idx,:2].to(torch.long)

    # Unordered candidate identity because axis sign is irrelevant.
    C=torch.sort(C,dim=1).values

    U=U.to(device)
    C=C.to(device)

    # Squared cosine matrix.
    G=(U@U.T).square()

    n=U.shape[0]

    # Number of shared tokens between every pair.
    a=C[:,0]
    b=C[:,1]

    overlap=(
        (a[:,None]==a[None,:]).to(torch.int8)
        +(a[:,None]==b[None,:]).to(torch.int8)
        +(b[:,None]==a[None,:]).to(torch.int8)
        +(b[:,None]==b[None,:]).to(torch.int8)
    )

    # Since each row has two distinct candidates and sorted pair,
    # overlap is 0,1,2 for off-diagonal pairs.
    tri=torch.triu(
        torch.ones(
            (n,n),
            dtype=torch.bool,
            device=device,
        ),
        diagonal=1,
    )

    print()
    print("="*100)
    print(task,pop,"N=",n)
    print("="*100)

    for k in [0,1,2]:
        mask=tri & (overlap==k)
        vals=G[mask]

        print(
            f"overlap={k}",
            f"pairs={vals.numel()}",
            f"mean_sqcos={float(vals.mean()) if vals.numel() else float('nan'):.8f}",
            f"median_sqcos={float(vals.median()) if vals.numel() else float('nan'):.8f}",
            f"d_times_mean={float(U.shape[1]*vals.mean()) if vals.numel() else float('nan'):.4f}",
        )

    # Also split by exact first/second identity in original ordered C2.
    del G,overlap,tri,U,C
    torch.cuda.empty_cache()


for pop,key in [
    ("primary","primary_selected_row_ids"),
    ("stable","stable_selected_row_ids"),
]:
    for task in ["lambada","triviaqa"]:
        summarize(task,pop,key)

print()
print("P2_CANDIDATE_OVERLAP_AUDIT_DONE=true")
