#!/bin/bash
#SBATCH --job-name=fisher_mc_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/fisher_mc_smoke_%j.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/fisher_mc_smoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"

"$PY" "$NEW/src/fisher_mc_worker.py" \
  --model-index 0 \
  --draw mc1 \
  --mode smoke \
  --row-batch 4

echo "FISHER_MC_SMOKE_TASK_PASS=true"
