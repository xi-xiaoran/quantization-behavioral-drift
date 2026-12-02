#!/bin/bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/p2_endpoint_formal_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/p2_endpoint_formal_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
OV="$WS/open_vocab_v1"
NEW="$WS/revision_experiments_v1"
MOD="$NEW/09_p2_complete_endpoint"

PY="$ROOT/envs/.conda_gptq/bin/python"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}"

IDX="$SLURM_ARRAY_TASK_ID"

echo "============================================================"
echo "P2 COMPLETE ENDPOINT FORMAL GPTQ/RTN"
echo "============================================================"
echo "job=$SLURM_JOB_ID"
echo "array=$IDX"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "python=$PY"

"$PY" "$NEW/src/p2_complete_endpoint_forward.py" \
  --p2-cell-index "$IDX" \
  --row-batch 8 \
  --method-batch 1 \
  --output-root "$MOD/forward/full"

"$PY" "$NEW/src/p2_complete_endpoint_reverse.py" \
  --p2-cell-index "$IDX" \
  --row-batch 8 \
  --method-batch 1 \
  --output-root "$MOD/reverse/full"

echo "P2_COMPLETE_ENDPOINT_FORMAL_PAIR_PASS=true cell=$IDX"
