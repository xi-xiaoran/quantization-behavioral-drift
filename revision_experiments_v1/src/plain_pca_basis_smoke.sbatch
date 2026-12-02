#!/bin/bash
#SBATCH --job-name=plain_pca_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --array=0-1
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/plain_pca_smoke_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/plain_pca_smoke_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"
REG="$NEW/02_plain_pca/PLAIN_PCA_SMOKE_REGISTRY.tsv"

LINE=$((SLURM_ARRAY_TASK_ID+2))

IFS=$'\t' read -r \
    ARRAY_ID REGIME TARGET_INDEX \
    < <(sed -n "${LINE}p" "$REG")

"$PY" "$NEW/src/plain_pca_basis_worker.py" \
    --regime "$REGIME" \
    --target-index "$TARGET_INDEX" \
    --smoke-one-cell

echo "PLAIN_PCA_SMOKE_TASK_PASS=true"
