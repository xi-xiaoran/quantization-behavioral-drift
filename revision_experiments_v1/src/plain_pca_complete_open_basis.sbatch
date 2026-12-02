#!/bin/bash
#SBATCH --job-name=pcsp_basis
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/pcsp_basis_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/pcsp_basis_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"
OV="$WS/open_vocab_v1"

PY="$ROOT/envs/.conda_awq/bin/python"
OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OPT:$OV/mechanism_v1/src:${PYTHONPATH:-}"

echo "============================================================"
echo "PLAIN PCA COMPLETE OPEN BASIS"
echo "============================================================"
echo "job=$SLURM_JOB_ID"
echo "array_id=$SLURM_ARRAY_TASK_ID"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

"$PY" \
  "$NEW/src/plain_pca_complete_basis_worker.py" \
  --array-id "$SLURM_ARRAY_TASK_ID" \
  --device cuda

echo "PLAIN_PCA_COMPLETE_OPEN_BASIS_JOB_PASS=true"
