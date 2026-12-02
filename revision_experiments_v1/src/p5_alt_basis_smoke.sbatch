#!/bin/bash
#SBATCH --job-name=p5_alt_basis_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --array=0-3
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/p5_alt_basis_smoke_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/p5_alt_basis_smoke_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"
REG="$NEW/01_p5_alt_folds/ALT_BASIS_SMOKE_REGISTRY.tsv"

LINE=$((SLURM_ARRAY_TASK_ID + 2))

read -r ARRAY_ID REGIME TARGET_INDEX FOLD_SEED < <(
    sed -n "${LINE}p" "$REG"
)

echo "array_id=$ARRAY_ID"
echo "regime=$REGIME"
echo "target_index=$TARGET_INDEX"
echo "fold_seed=$FOLD_SEED"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

"$PY" "$NEW/src/p5_alt_basis_worker.py" \
    --regime "$REGIME" \
    --target-index "$TARGET_INDEX" \
    --fold-seed "$FOLD_SEED" \
    --smoke-one-cell

echo "P5_ALT_BASIS_SMOKE_TASK_PASS=true"
