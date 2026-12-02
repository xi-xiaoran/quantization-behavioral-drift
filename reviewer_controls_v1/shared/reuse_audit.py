#!/usr/bin/env python3
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
RC = WS / "reviewer_controls_v1"

TASKS = [
    "arc_challenge",
    "squad2_answerability",
    "truthfulqa_mc",
    "hellaswag",
    "piqa",
]

FORMAL = {
    "gptq": WS / "outputs/phase1_mechanism_v1",
    "awq": WS / "outputs/phase1_mechanism_awq_w4_v1",
    "rtn": WS / "outputs/phase1_mechanism_rtn_w4_v1",
}

REGISTRIES = {
    "gptq": WS / "registry/phase1_mechanism_pipeline_registry_v1.json",
    "awq": WS / "awq_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json",
    "rtn": WS / "rtn_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json",
}

def sha256(path, block=1024*1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def load_json(p):
    with open(p) as f:
        return json.load(f)

def manifest_pass(path):
    if not path.is_file():
        return False, None
    try:
        x = load_json(path)
        return x.get("status") == "PASS", x
    except Exception:
        return False, None

rows = []
summary = {}

for quantizer, root in FORMAL.items():
    collection_root = root / "collection"
    basis_root = root / "basis"
    causal_root = root / "causal"

    target_dirs = sorted(
        [p for p in collection_root.iterdir() if p.is_dir()]
    ) if collection_root.is_dir() else []

    qtargets = [p for p in target_dirs if p.name.startswith("q__")]
    fptargets = [p for p in target_dirs if p.name.startswith("fp__")]

    hidden_total = 0
    hidden_missing = []
    collection_manifest_fail = []

    for target in target_dirs:
        ok, manifest = manifest_pass(target / "manifest.json")
        if not ok:
            collection_manifest_fail.append(str(target))

        for task in TASKS:
            hp = target / task / "hidden.pt"
            exists = hp.is_file()
            if exists:
                hidden_total += 1
            else:
                hidden_missing.append(str(hp))

            rows.append({
                "quantizer": quantizer,
                "artifact": "collection_hidden",
                "target_id": target.name,
                "task": task,
                "path": str(hp),
                "exists": exists,
                "size_bytes": hp.stat().st_size if exists else None,
                "sha256": sha256(hp) if exists else None,
            })

    basis_dirs = sorted(
        [p for p in basis_root.iterdir() if p.is_dir()]
    ) if basis_root.is_dir() else []

    basis_pass = 0
    for p in basis_dirs:
        ok, _ = manifest_pass(p / "manifest.json")
        basis_pass += int(ok)

    causal_manifests = list(causal_root.glob("**/manifest.json")) \
        if causal_root.is_dir() else []
    causal_pass = 0
    for p in causal_manifests:
        ok, _ = manifest_pass(p)
        causal_pass += int(ok)

    summary[quantizer] = {
        "formal_root": str(root),
        "fp_collection_targets": len(fptargets),
        "q_collection_targets": len(qtargets),
        "all_collection_targets": len(target_dirs),
        "hidden_pt_total": hidden_total,
        "hidden_pt_missing": hidden_missing,
        "collection_manifest_fail": collection_manifest_fail,
        "basis_targets": len(basis_dirs),
        "basis_pass": basis_pass,
        "causal_manifest_count": len(causal_manifests),
        "causal_pass": causal_pass,
    }

# --------------------------------------------------------
# Registry path/key probe.
# --------------------------------------------------------
registry_candidates = []

def walk(x, keypath, quantizer):
    if isinstance(x, dict):
        for k, v in x.items():
            walk(v, keypath + [str(k)], quantizer)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            walk(v, keypath + [str(i)], quantizer)
    elif isinstance(x, str):
        kp = ".".join(keypath)
        lower = kp.lower()
        if any(tok in lower for tok in [
            "path", "checkpoint", "revision", "model"
        ]):
            exists = os.path.exists(x)
            registry_candidates.append({
                "quantizer": quantizer,
                "keypath": kp,
                "value": x,
                "exists": exists,
            })

for q, rp in REGISTRIES.items():
    if rp.is_file():
        walk(load_json(rp), [], q)

with open(RC / "shared/reuse_inventory.csv", "w", newline="") as f:
    cols = [
        "quantizer", "artifact", "target_id", "task",
        "path", "exists", "size_bytes", "sha256"
    ]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

with open(RC / "shared/registry_path_candidates.csv", "w", newline="") as f:
    cols = ["quantizer", "keypath", "value", "exists"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(registry_candidates)

with open(RC / "shared/reuse_audit.json", "w") as f:
    json.dump({
        "status": "PASS" if all(
            len(v["hidden_pt_missing"]) == 0
            and len(v["collection_manifest_fail"]) == 0
            for v in summary.values()
        ) else "FAIL",
        "formal": summary,
        "registry_candidate_rows": len(registry_candidates),
    }, f, indent=2)

print(json.dumps({
    "reuse_audit": str(RC / "shared/reuse_audit.json"),
    "inventory": str(RC / "shared/reuse_inventory.csv"),
    "registry_candidates": str(
        RC / "shared/registry_path_candidates.csv"
    ),
    "summary": summary,
}, indent=2))
