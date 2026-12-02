#!/bin/bash
#SBATCH --job-name=fisher_mc_full
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --array=0-9%2
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/fisher_mc_full_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/fisher_mc_full_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"
REG="$NEW/04_fisher_mc_seed/FISHER_MC_FORMAL_REGISTRY.tsv"

LINE=$((SLURM_ARRAY_TASK_ID+2))

IFS=$'\t' read -r \
    ARRAY_ID \
    DRAW \
    MODEL_INDEX \
    MODEL_TAG \
    < <(sed -n "${LINE}p" "$REG")

if [ "$ARRAY_ID" != "$SLURM_ARRAY_TASK_ID" ]; then
    echo "registry/array mismatch" >&2
    exit 2
fi

echo "array_id=$ARRAY_ID"
echo "draw=$DRAW"
echo "model_index=$MODEL_INDEX"
echo "model_tag=$MODEL_TAG"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"

"$PY" "$NEW/src/fisher_mc_worker.py" \
    --model-index "$MODEL_INDEX" \
    --draw "$DRAW" \
    --mode full \
    --row-batch 4

echo "FISHER_MC_FORMAL_TASK_PASS=true"
