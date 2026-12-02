#!/usr/bin/env python3
"""Read-only preflight for Module 17 (writes nothing). Checks registries, condition ids, layers,
frozen behaviour files for the GATE cells, data files, and where the (re-)quantized checkpoints live."""
import csv
import json
from pathlib import Path

WS = Path("/path/to/root/workspace")
MOD = WS / "revision_experiments_v1/17_readout_sharing_grid"
PIPE = {"gptq": WS / "registry/phase1_mechanism_pipeline_registry_v1.json",
        "awq": WS / "awq_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json",
        "rtn": WS / "rtn_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json"}
COND = {"gptq": WS / "registry/phase_a_condition_registry.json",
        "awq": WS / "awq_formal_workspace_v1/registry/phase_awq_w4_formal_condition_registry_v1.json",
        "rtn": WS / "rtn_formal_workspace_v1/registry/rtn_formal_condition_registry_v1.json"}
BEH = {"gptq": WS / "outputs/phase1_mechanism_v1/collection",
       "awq": WS / "outputs/phase1_mechanism_awq_w4_v1/collection",
       "rtn": WS / "outputs/phase1_mechanism_rtn_w4_v1/collection"}
TASKS = ["piqa", "arc_challenge", "hellaswag", "squad2_answerability"]
bad = []


def check(ok, msg):
    print(("OK   " if ok else "FAIL ") + msg)
    if not ok:
        bad.append(msg)


reg = list(csv.DictReader(open(MOD / "protocol/RS17_CELL_REGISTRY_v1.tsv"), delimiter="\t"))
check(len(reg) == 225, f"cell registry rows = {len(reg)}")
for q in PIPE:
    check(PIPE[q].is_file(), f"pipeline registry {q}: {PIPE[q]}")
    check(COND[q].is_file(), f"condition registry {q}: {COND[q]}")
pipes = {q: json.loads(PIPE[q].read_text()) for q in PIPE if PIPE[q].is_file()}
conds = {q: json.loads(COND[q].read_text()) for q in COND if COND[q].is_file()}
for q, P in pipes.items():
    ids = {c["condition_id"] for c in P["conditions"]}
    tl = {(t["condition_id"], int(t["layer"])) for t in P["causal_targets"]}
    for c in reg:
        lq = "rtn" if c["perturbation"] == "noise" else c["perturbation"]
        if lq != q:
            continue
        if c["condition_id"] not in ids:
            check(False, f"cell {c['cell']}: {c['condition_id']} not in {q} pipeline registry")
        if (c["condition_id"], int(c["layer"])) not in tl:
            check(False, f"cell {c['cell']}: layer {c['layer']} not a causal target of {c['condition_id']}")
    print(f"{q}: models {[m['model_tag'] for m in P['models']]}")
    for cid in sorted({c['condition_id'] for c in reg if (('rtn' if c['perturbation'] == 'noise' else c['perturbation']) == q)}):
        cc = next((x for x in P["conditions"] if x["condition_id"] == cid), None)
        if cc is None:
            continue
        d = Path(cc["checkpoint_dir"])
        try:
            rel = d.relative_to(WS)
        except ValueError:
            rel = None
        check(rel is not None, f"{cid}: checkpoint_dir under WS ({d})")
        print(f"     frozen shards present={(d / 'config.json').is_file()}  requant={'yes' if (MOD / 'requant_checkpoints' / str(rel) / 'config.json').exists() else 'no'}")
for q, C in conds.items():
    for i, c in enumerate(C["conditions"]):
        print(f"{q} cond[{i}] {c['condition_id']} array_index={c.get('array_index')} condition_index={c.get('condition_index')}")
for q in BEH:
    for c in reg:
        if c["experiment"] != "GATE" or c["perturbation"] != q:
            continue
        for tid in (f"fp__{c['model_tag']}", f"q__{c['condition_id']}"):
            n = sum((BEH[q] / tid / t / "behavior.jsonl").is_file() for t in TASKS)
            check(n == 4, f"GATE frozen behaviour {q}/{tid}: {n}/4 tasks")
for t in TASKS:
    check((WS / "data/evaluation" / t / "data.jsonl").is_file(), f"eval data {t}")
for t in ["gsm8k", "lambada", "triviaqa"]:
    p = WS / "open_vocab_v1/datasets/frozen" / f"{t}.jsonl"
    check(p.is_file(), f"open-vocab rows {t}")
    if p.is_file():
        first = json.loads(p.open().readline())
        print(f"     model_tokens keys: {sorted(first.get('model_tokens', {}))}")
check((WS / "protocol/evaluation_scoring_v1.json").is_file(), "evaluation_scoring_v1.json")
sc = json.loads((WS / "protocol/evaluation_scoring_v1.json").read_text())
print("     choice_format:", repr(sc.get("choice_format")))
for k, v in sc.get("prompt_templates", {}).items():
    print(f"     template {k}: {v!r}")
m16 = WS / "revision_experiments_v1/16_readout_sharing_2x2/requant_checkpoints/gptq/w4a16/g128"
for d in ("qwen25_7b_instruct", "mistral7b_instruct_v03"):
    check((m16 / d / "c4_v1/condition_manifest.json").is_file(), f"Module 16 re-quantized GPTQ {d}")
print("\nPREFLIGHT", "PASS" if not bad else f"FAIL ({len(bad)})")
