#!/bin/bash
#SBATCH --job-name=fisher_rand_basis
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --nodelist=NODE_H200
#SBATCH --array=0-14%2
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/fisher_rand_basis_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/fisher_rand_basis_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"
REG="$NEW/03_fisher_random/FISHER_RANDOM_FORMAL_REGISTRY.tsv"

LINE=$((SLURM_ARRAY_TASK_ID+2))

IFS=$'\t' read -r \
    ARRAY_ID \
    MODEL_INDEX \
    TASK_INDEX \
    MODEL_TAG \
    TASK \
    LAYER \
    < <(sed -n "${LINE}p" "$REG")

if [ "$ARRAY_ID" != "$SLURM_ARRAY_TASK_ID" ]; then
    echo "registry/array mismatch" >&2
    exit 2
fi

echo "array_id=$ARRAY_ID"
echo "model_index=$MODEL_INDEX"
echo "task_index=$TASK_INDEX"
echo "model_tag=$MODEL_TAG"
echo "task=$TASK"
echo "layer=$LAYER"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"

"$PY" "$NEW/src/fisher_random_basis_worker.py" \
    --model-index "$MODEL_INDEX" \
    --task-index "$TASK_INDEX" \
    --mode full

echo "FISHER_RANDOM_BASIS_FORMAL_TASK_PASS=true"
