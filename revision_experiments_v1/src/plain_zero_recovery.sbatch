#!/bin/bash
#SBATCH --job-name=plain_zfix
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/plain_zero_recovery_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/plain_zero_recovery_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"
OV="$WS/open_vocab_v1"

PY="$ROOT/envs/.conda_awq/bin/python"

OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"
BASEPYTHONPATH="$WS/reviewer_controls_v1/formal_src:$OV/mechanism_v1/src"

export PYTHONPATH="$OPT:$BASEPYTHONPATH:${PYTHONPATH:-}"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "PLAIN PCA ZERO-REPLAY RECOVERY"
echo "job=$SLURM_JOB_ID"
echo "array=$SLURM_ARRAY_TASK_ID"
echo "host=$(hostname)"
echo "python=$PY"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"
echo "start=$(date -Is)"
echo "============================================================"

"$PY" \
  "$NEW/src/revision_basis_r16_causal_plain_zero_recovery.py" \
  --module plain \
  --array-id "$SLURM_ARRAY_TASK_ID"

echo "end=$(date -Is)"
echo "PLAIN_ZERO_RECOVERY_TASK_PASS=true"
