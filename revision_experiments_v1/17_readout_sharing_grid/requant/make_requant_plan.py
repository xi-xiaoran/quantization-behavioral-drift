#!/usr/bin/env python3
"""Redirected copies of the frozen GPTQ / AWQ / RTN condition registries + the re-quantization plan.

Only checkpoint_dir and condition_manifest are rewritten (WS/<rel>  ->  MOD/requant_checkpoints/<rel>);
everything else (calibration token pack + SHA256, seeds, hyper-parameters) is copied verbatim, so the
unmodified frozen quantization scripts can be run against them. The frozen trees are never touched.
GPTQ Qwen-7B / Mistral-7B C4 were already re-quantized in Module 16 and are linked, not redone.
Writes requant_ws/registry/*.json and requant_ws/REQUANT_PLAN.tsv (quantizer, index, condition_id).
"""
import hashlib
import json
import os
from pathlib import Path

WS = Path("/path/to/root/workspace")
MOD = WS / "revision_experiments_v1/17_readout_sharing_grid"
M16 = WS / "revision_experiments_v1/16_readout_sharing_2x2"
NEW = MOD / "requant_checkpoints"
RW = MOD / "requant_ws"
MODELS = ["qwen25_7b_instruct", "qwen25_14b_instruct", "llama31_8b_instruct",
          "mistral7b_instruct_v03", "mistral_nemo_instruct_2407"]
SRC = {
    "gptq": (WS / "registry/phase_a_condition_registry.json", RW / "registry/phase_a_condition_registry.json"),
    "awq": (WS / "awq_formal_workspace_v1/registry/phase_awq_w4_formal_condition_registry_v1.json",
            RW / "registry/awq_formal_condition_registry.json"),
    "rtn": (WS / "rtn_formal_workspace_v1/registry/rtn_formal_condition_registry_v1.json",
            RW / "registry/rtn_formal_condition_registry.json"),
}
PIPE = {
    "gptq": WS / "registry/phase1_mechanism_pipeline_registry_v1.json",
    "awq": WS / "awq_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json",
    "rtn": WS / "rtn_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json",
}
WANT = {"gptq": [f"gptq-w4a16-g128__{m}__calib-c4_v1" for m in MODELS],
        "awq": [f"awq-w4a16-g128__{m}__calib-c4_v1" for m in MODELS],
        "rtn": [f"rtn-w4a16-g128__{m}__calib-na" for m in MODELS]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest_ok(p):
    if not Path(p).is_file():
        return False
    m = json.loads(Path(p).read_text())
    return str(m.get("status", m.get("completed", ""))).upper() in ("PASS", "TRUE")


plan = []
for q, (src, dst) in SRC.items():
    reg = json.loads(src.read_text())
    pipe = {c["condition_id"]: c for c in json.loads(PIPE[q].read_text())["conditions"]}
    for i, c in enumerate(reg["conditions"]):
        cid = c["condition_id"]
        if cid in WANT[q]:
            if cid not in pipe:
                raise SystemExit(f"{cid} missing from pipeline registry {PIPE[q]}")
            if Path(pipe[cid]["checkpoint_dir"]).resolve() != Path(c["checkpoint_dir"]).resolve():
                raise SystemExit(f"checkpoint_dir differs between condition and pipeline registry for {cid}")
        for key in ("checkpoint_dir", "condition_manifest"):
            c[key] = str(NEW / Path(c[key]).relative_to(WS))
        if cid not in WANT[q]:
            continue
        idx = {"gptq": i, "awq": int(c.get("array_index", i)), "rtn": int(c.get("condition_index", i))}[q]
        if q == "awq" and int(c["array_index"]) != i:
            raise SystemExit(f"awq array_index mismatch {cid}")
        man = Path(c["condition_manifest"])
        if q == "gptq" and not man.exists():
            m16_root = M16 / "requant_checkpoints" / man.parent.relative_to(NEW / "checkpoints")
            if manifest_ok(m16_root / "condition_manifest.json"):
                man.parent.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(m16_root, man.parent)
                print(f"linked Module 16 re-quantized checkpoint: {man.parent} -> {m16_root}")
        # A timed-out attempt leaves only condition_root/_attempts/<job> (per-job, never reused) -> still TODO.
        # PARTIAL = a final checkpoint dir or manifest exists without a PASS manifest (inspect by hand).
        if manifest_ok(man):
            state = "DONE"
        elif Path(c["checkpoint_dir"]).exists() or man.exists():
            state = "PARTIAL"
        else:
            state = "TODO"
        plan.append((q, idx, cid, state, str(man.parent)))
    reg["_rs17_redirect"] = {"source_registry": str(src), "source_registry_sha256": sha(src),
                             "rewritten_fields": ["checkpoint_dir", "condition_manifest"],
                             "reason": "frozen quantized checkpoints were deleted (2026-10-14)"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(reg, indent=2, sort_keys=True) + "\n")
    print("wrote", dst)

with open(RW / "REQUANT_PLAN.tsv", "w") as f:
    f.write("quantizer\tindex\tcondition_id\tstate\tcondition_root\n")
    for row in plan:
        f.write("\t".join(map(str, row)) + "\n")
for row in plan:
    print("\t".join(map(str, row[:4])))
bad = [r for r in plan if r[3] == "PARTIAL"]
if bad:
    raise SystemExit(f"partial re-quantization outputs exist (inspect, do not overwrite): {[r[2] for r in bad]}")
