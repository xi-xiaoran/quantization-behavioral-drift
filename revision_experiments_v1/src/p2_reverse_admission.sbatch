#!/bin/bash
#SBATCH --job-name=p2rev_admit
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/p2_reverse_admission_%j.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/p2_reverse_admission_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"

"$PY" "$NEW/src/p2_reverse_formal.py" \
  --p2-cell-index 0 \
  --row-batch 8 \
  --method-batch 1

echo "P2_REVERSE_ADMISSION_TASK_PASS=true"
