#!/bin/bash
#SBATCH --job-name=fisher_rand_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/fisher_rand_smoke_%j.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/fisher_rand_smoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"

"$PY" "$NEW/src/fisher_random_basis_worker.py" \
  --model-index 0 \
  --task-index 0 \
  --mode smoke \
  --smoke-one-fold

echo "FISHER_RANDOM_BASIS_SMOKE_TASK_PASS=true"
