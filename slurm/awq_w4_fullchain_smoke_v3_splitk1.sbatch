#!/usr/bin/env bash
#SBATCH -J pfq_awq_smoke_sk1
#SBATCH -p YOUR_PARTITION
#SBATCH --nodelist=NODE_H200
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=140G
#SBATCH -t 03:00:00
#SBATCH -o /path/to/root/workspace/logs/pfq_awq_fullsmoke_%j.out
#SBATCH -e /path/to/root/workspace/logs/pfq_awq_fullsmoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
ENVS="$ROOT/envs"

PY="$ENVS/.conda_awq/bin/python"
SRC="$WS/src/awq_w4_v1"
AWS="$WS/awq_smoke_workspace_v1"

OUT="$WS/outputs/phase1_mechanism_awq_w4_smoke_v1/job_${SLURM_JOB_ID}"

module purge
module load YOUR_ANACONDA_MODULE
module load YOUR_CUDA_MODULE

export HF_HOME="$ROOT/hf"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_EXTENSIONS_DIR="$ROOT/.cache/torch_extensions_awq"
export TMPDIR="$ROOT/tmp"
export PYTHONPATH="$SRC:${PYTHONPATH:-}"

mkdir -p "$OUT"

FP="fp__qwen25_7b_instruct"
CID="awq-w4a16-g128__qwen25_7b_instruct__calib-c4_v1"
Q="q__${CID}"

echo "============================================================"
echo "AWQ FULLCHAIN SMOKE START"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "out=$OUT"
echo "============================================================"

###############################################################################
# E1 / collection
###############################################################################

"$PY" "$SRC/cfv1_collect.py" \
  --workspace "$AWS" \
  --target-id "$FP" \
  --smoke-rows-per-task 25 \
  --batch-size 1 \
  --output-root "$OUT"

"$PY" "$SRC/cfv1_collect.py" \
  --workspace "$AWS" \
  --target-id "$Q" \
  --smoke-rows-per-task 25 \
  --batch-size 1 \
  --output-root "$OUT"

###############################################################################
# E2 / basis
###############################################################################

"$PY" "$SRC/cfv1_fit_basis.py" \
  --workspace "$AWS" \
  --target-id "$FP" \
  --input-root "$OUT" \
  --output-root "$OUT" \
  --technical-smoke

"$PY" "$SRC/cfv1_fit_basis.py" \
  --workspace "$AWS" \
  --target-id "$Q" \
  --input-root "$OUT" \
  --output-root "$OUT" \
  --technical-smoke

###############################################################################
# E3–E6
###############################################################################

for LAYER in 14 21 27
do
  "$PY" "$SRC/cfv1_causal.py" \
    --workspace "$AWS" \
    --target-id "${CID}__layer-${LAYER}" \
    --input-root "$OUT" \
    --output-root "$OUT" \
    --technical-smoke \
    --smoke-ranks 1,2,4,8 \
    --row-batch 1 \
    --method-batch 8
done

###############################################################################
# Aggregate + audit
###############################################################################

"$PY" "$SRC/cfv1_aggregate.py" \
  --workspace "$AWS" \
  --input-root "$OUT" \
  --output-root "$OUT" \
  --technical-smoke

"$PY" "$SRC/cfv1_audit.py" \
  --workspace "$AWS" \
  --input-root "$OUT" \
  --technical-smoke

test -s "$OUT/SMOKE_AUDIT.json"

"$PY" - "$OUT/SMOKE_AUDIT.json" <<'PY'
import json
import sys

x = json.load(open(sys.argv[1]))

assert x["status"] == "PASS"
assert x["technical_smoke"] is True
assert x["scientific_output"] is False

assert x["counts"] == {
    "collection": 2,
    "basis": 2,
    "causal": 3,
}

print("AWQ_E1_E6_FULLCHAIN_SMOKE_AUDIT_PASS=true")
PY

echo "AWQ_E1_E6_FULLCHAIN_SMOKE_PASS=true"
echo "scientific_output=false"
echo "smoke_root=$OUT"
