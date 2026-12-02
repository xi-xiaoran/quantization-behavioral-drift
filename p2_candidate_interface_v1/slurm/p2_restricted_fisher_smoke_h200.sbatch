#!/usr/bin/env bash
#SBATCH --job-name=p2_fish_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/p2_candidate_interface_v1/logs/fisher_smoke_%A_%a.out
#SBATCH --error=/path/to/root/workspace/p2_candidate_interface_v1/logs/fisher_smoke_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
PROJ="$ROOT/workspace"
OV="$PROJ/open_vocab_v1"
P2="$PROJ/p2_candidate_interface_v1"
PY="$ROOT/envs/.conda_gptq/bin/python"

CELLS=(6 16 23)
CELL="${CELLS[$SLURM_ARRAY_TASK_ID]}"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}"

echo "=== P2 RESTRICTED FISHER SMOKE ==="
echo "ARRAY=$SLURM_ARRAY_TASK_ID P2_CELL=$CELL"
date
hostname

"$PY" "$P2/src/p2_restricted_fisher.py" \
  --p2-cell-index "$CELL" \
  --mode smoke \
  --row-batch 4
