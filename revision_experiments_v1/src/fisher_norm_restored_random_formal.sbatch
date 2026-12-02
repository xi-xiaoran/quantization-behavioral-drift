#!/bin/bash
#SBATCH --job-name=fnrr_formal
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/fnrr_formal_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/fnrr_formal_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"
OV="$WS/open_vocab_v1"
MOD="$NEW/10_fisher_norm_restored_random"
REG="$NEW/03_fisher_random/FISHER_RANDOM_CAUSAL_FORMAL_REGISTRY.tsv"

IDX="$SLURM_ARRAY_TASK_ID"

QZ=$(
python3 - "$REG" "$IDX" <<'PY'
import csv,sys
p=sys.argv[1]
idx=int(sys.argv[2])
with open(p,newline="") as f:
    rows=list(csv.DictReader(f,delimiter="\t"))
hits=[r for r in rows if int(r["array_id"])==idx]
if len(hits)!=1:
    raise SystemExit(f"registry lookup failed id={idx}")
if hits[0]["control"]!="random":
    raise SystemExit(f"unexpected control {hits[0]}")
print(hits[0]["quantizer"])
PY
)

GPTQPY="$ROOT/envs/.conda_gptq/bin/python"
AWQPY="$ROOT/envs/.conda_awq/bin/python"
OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

case "$QZ" in
  gptq)
    PY="$GPTQPY"
    ;;
  awq|rtn)
    PY="$AWQPY"
    ;;
  *)
    echo "UNKNOWN_QUANTIZER=$QZ"
    exit 2
    ;;
esac

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OPT:$OV/mechanism_v1/src:${PYTHONPATH:-}"

echo "============================================================"
echo "FISHER NORM-RESTORED RANDOM FORMAL"
echo "============================================================"
echo "job=$SLURM_JOB_ID"
echo "array_id=$IDX"
echo "quantizer=$QZ"
echo "python=$PY"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

if [ "$QZ" = "awq" ]; then
  "$PY" - <<'PY'
import awq,torch
print("AWQ_IMPORT_PRECHECK=true")
print("torch=",torch.__version__)
PY
fi

"$PY" "$NEW/src/fisher_norm_restored_random_causal.py" \
  --array-id "$IDX" \
  --output-root "$MOD/causal/full"

echo "FISHER_NORM_RESTORED_FORMAL_PAIR_PASS=true array_id=$IDX qz=$QZ"
