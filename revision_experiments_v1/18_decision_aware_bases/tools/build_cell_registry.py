#!/usr/bin/env python3
"""Build protocol/RS18_CELL_REGISTRY_v1.tsv: 20 units x (9 decision-aware cells + 2 independent-pool cells)."""
import csv, sys
from pathlib import Path
MODELS = [("qwen25_7b_instruct", 27), ("qwen25_14b_instruct", 47), ("llama31_8b_instruct", 31),
          ("mistral7b_instruct_v03", 31), ("mistral_nemo_instruct_2407", 39)]
PERTS = ["gptq", "awq", "rtn", "noise"]
def cid(p, m):
    return {"gptq": f"gptq-w4a16-g128__{m}__calib-c4_v1", "awq": f"awq-w4a16-g128__{m}__calib-c4_v1"}.get(p, f"rtn-w4a16-g128__{m}__calib-na")
GROUPS = {"A": [("E2", "letters"), ("E2", "sharedwords"), ("E2", "pool5"), ("POOLB", "pool20b")],
          "B": [("E2", "pool20"), ("E2", "pool80"), ("E2", "pool200"), ("POOLB", "pool200b")],
          "C": [("O", "openvocab"), ("E1", "digit"), ("E1", "nondigit")]}
cells, job = [], 0
for m, layer in MODELS:
    for p in PERTS:
        for g, items in GROUPS.items():
            for exp, arm in items:
                cells.append(dict(cell=len(cells), job=job, group=g, experiment=exp, arm=arm, model_tag=m,
                                  perturbation=p, condition_id=cid(p, m), layer=layer))
            job += 1
out = Path(sys.argv[1] if len(sys.argv) > 1 else "protocol/RS18_CELL_REGISTRY_v1.tsv")
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(cells[0]), delimiter="\t"); wr.writeheader(); wr.writerows(cells)
print(f"cells={len(cells)} jobs={job} -> {out}")
