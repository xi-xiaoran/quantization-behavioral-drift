#!/bin/bash
#SBATCH --job-name=p2rev_full
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --array=1-24%2
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/p2_reverse_full_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/p2_reverse_full_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"

echo "array_task=$SLURM_ARRAY_TASK_ID"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"

"$PY" "$NEW/src/p2_reverse_formal.py" \
  --p2-cell-index "$SLURM_ARRAY_TASK_ID" \
  --row-batch 8 \
  --method-batch 1

echo "P2_REVERSE_ARRAY_TASK_PASS=true"
