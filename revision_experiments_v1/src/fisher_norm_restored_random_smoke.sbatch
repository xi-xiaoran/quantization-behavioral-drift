#!/bin/bash
#SBATCH --job-name=fnrr_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/fnrr_smoke_%j.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/fnrr_smoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"
OV="$WS/open_vocab_v1"
MOD="$NEW/10_fisher_norm_restored_random"

PY="$ROOT/envs/.conda_awq/bin/python"
OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OPT:$OV/mechanism_v1/src:${PYTHONPATH:-}"

REG="$NEW/03_fisher_random/FISHER_RANDOM_CAUSAL_FORMAL_REGISTRY.tsv"

IDX=$(
python3 - "$REG" <<'PY'
import csv,sys

with open(sys.argv[1],newline="") as f:
    rows=list(csv.DictReader(f,delimiter="\t"))

hits=[
    r for r in rows
    if r["quantizer"]=="awq"
    and r["model_tag"]=="qwen25_7b_instruct"
    and "calib-c4" in r["condition_id"]
    and r["control"]=="random"
]

if len(hits)!=1:
    raise SystemExit(
        f"expected one AWQ Qwen7 c4 row, got {hits}"
    )

print(hits[0]["array_id"])
PY
)

echo "============================================================"
echo "FISHER NORM-RESTORED RANDOM SMOKE"
echo "============================================================"
echo "job=$SLURM_JOB_ID"
echo "array_id=$IDX"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

"$PY" - <<'PY'
import awq,torch
print("AWQ_IMPORT_PRECHECK=true")
print("torch=",torch.__version__)
PY

"$PY" "$NEW/src/fisher_norm_restored_random_causal.py" \
  --array-id "$IDX" \
  --output-root "$MOD/causal/smoke"

echo
echo "================ VALIDATE ================"

"$PY" - "$MOD" <<'PY'
from pathlib import Path
import json,torch,sys

MOD=Path(sys.argv[1])

mans=list(
    (MOD/"causal/smoke").glob(
        "*/*/layer_*/manifest.json"
    )
)

if len(mans)!=1:
    raise RuntimeError(
        f"expected one smoke manifest, got {mans}"
    )

mp=mans[0]
m=json.load(open(mp))

if m.get("status")!="PASS":
    raise RuntimeError(
        f"manifest not PASS: {m}"
    )

methods=[
    "random_remaining_normmatch_core16",
    "random_removed_normmatch_fisher_removed",
]

if m.get("methods")!=methods:
    raise RuntimeError(
        f"method mismatch {m.get('methods')}"
    )

task_files=sorted(
    mp.parent.glob("*/causal.pt")
)

if len(task_files)!=3:
    raise RuntimeError(
        f"expected 3 task payloads, got {task_files}"
    )

rows=0

for p in task_files:
    x=torch.load(
        p,
        map_location="cpu",
        weights_only=False,
    )

    if x["method_names"]!=methods:
        raise RuntimeError(
            f"{p}: payload method mismatch"
        )

    n=int(x["all_natural_flip_count"])

    if tuple(x["q_patched_pred"].shape)!=(n,2):
        raise RuntimeError(
            f"{p}: Q shape mismatch"
        )

    if tuple(x["fp_patched_pred"].shape)!=(n,2):
        raise RuntimeError(
            f"{p}: FP shape mismatch"
        )

    if len(x["patch_meta"])!=n:
        raise RuntimeError(
            f"{p}: patch_meta mismatch"
        )

    for z in x["patch_meta"]:
        a=float(z["primary_patch_norm"])
        b=float(z["primary_target_core16_norm"])

        if abs(a-b) > 1e-5*max(1.0,abs(a),abs(b)):
            raise RuntimeError(
                f"{p}: primary norm mismatch {a} {b}"
            )

        a=float(z["secondary_removed_matched_norm"])
        b=float(z["secondary_target_fisher_removed_norm"])

        if abs(a-b) > 1e-5*max(1.0,abs(a),abs(b)):
            raise RuntimeError(
                f"{p}: secondary removed norm mismatch "
                f"{a} {b}"
            )

        if (
            int(z["target_random_rank"])
            != int(z["fisher95_rank"])
        ):
            raise RuntimeError(
                f"{p}: rank mismatch"
            )

    rows += n

    print(
        p.parent.name,
        "PASS",
        "rows=",
        n,
    )

print("natural_flip_rows =",rows)
print("FISHER_NORM_RESTORED_SMOKE_PASS=true")
PY

echo "FISHER_NORM_RESTORED_SMOKE_JOB_PASS=true"
