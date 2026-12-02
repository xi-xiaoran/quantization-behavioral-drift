#!/usr/bin/env python3
"""Build protocol/RS17_CELL_REGISTRY_v1.tsv (cells grouped into Slurm jobs that share one model pair)."""
import csv
import sys
from pathlib import Path

MODELS = [  # model_tag, (early, mid, last) causal-target layers from the frozen registry
    ("qwen25_7b_instruct", (14, 21, 27)),
    ("qwen25_14b_instruct", (24, 36, 47)),
    ("llama31_8b_instruct", (16, 24, 31)),
    ("mistral7b_instruct_v03", (16, 24, 31)),
    ("mistral_nemo_instruct_2407", (20, 30, 39)),
]
PERTS = ["gptq", "awq", "rtn", "noise"]


def cid(p, m):
    if p == "gptq":
        return f"gptq-w4a16-g128__{m}__calib-c4_v1"
    if p == "awq":
        return f"awq-w4a16-g128__{m}__calib-c4_v1"
    return f"rtn-w4a16-g128__{m}__calib-na"      # rtn and noise (noise = FP + RTN-norm-matched noise)


cells, job = [], 0


def add(group, items):
    global job
    for exp, arm, prot, layer in items:
        cells.append(dict(cell=len(cells), job=job, group=group, experiment=exp, arm=arm, protocol=prot,
                          model_tag=m, perturbation=p, condition_id=cid(p, m), layer=layer))
    job += 1


for m, (l_early, l_mid, l_last) in MODELS:
    for p in PERTS:
        a = ([("GATE", "letters", "v1", l_last)] if p != "noise" else []) + [
            ("E2", "letters", "v2", l_last), ("E2", "sharedwords", "v2", l_last), ("E2", "pool5", "v2", l_last)]
        add("A", a)
        add("B", [("E2", "pool20", "v2", l_last), ("E2", "pool80", "v2", l_last), ("E2", "pool200", "v2", l_last)])
        add("C", [("O", "openvocab", "v2", l_last), ("E1", "digit", "v2", l_last), ("E1", "nondigit", "v2", l_last)])
        if p == "gptq":
            for L in (l_early, l_mid):
                add("D", [("E2", "letters", "v2", L), ("E2", "sharedwords", "v2", L), ("E2", "pool200", "v2", L)])

out = Path(sys.argv[1] if len(sys.argv) > 1 else "protocol/RS17_CELL_REGISTRY_v1.tsv")
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cells[0]), delimiter="\t")
    w.writeheader()
    w.writerows(cells)
print(f"cells={len(cells)} jobs={job} -> {out}")
