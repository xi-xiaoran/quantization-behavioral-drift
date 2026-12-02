#!/bin/bash
#SBATCH --job-name=pcsp_zero_diag
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/pcsp_zero_diag_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/pcsp_zero_diag_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"
REG="$NEW/11_plain_pca_complete_spectrum/PLAIN_PCA_COMPLETE_CAUSAL_REGISTRY.tsv"

IDX="$SLURM_ARRAY_TASK_ID"

QZ=$(awk -F'\t' -v id="$IDX" \
  'NR>1 && $1==id {print $7}' "$REG")

if [ -z "$QZ" ]; then
  echo "registry lookup failed array_id=$IDX"
  exit 1
fi

if [ "$QZ" = "gptq" ]; then
  PY="$ROOT/envs/.conda_gptq/bin/python"
else
  PY="$ROOT/envs/.conda_awq/bin/python"
fi

OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"
RC="$WS/reviewer_controls_v1/formal_src"
OV="$WS/open_vocab_v1/mechanism_v1/src"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OPT:$RC:$OV:${PYTHONPATH:-}"

echo "============================================================"
echo "PLAIN PCA COMPLETE CAUSAL FULL"
echo "============================================================"
echo "job=$SLURM_JOB_ID"
echo "array_id=$IDX"
echo "quantizer=$QZ"
echo "python=$PY"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

"$PY" \
  "$NEW/src/plain_pca_complete_zero_full_diagnostic.py" \
  --array-id "$IDX" \
  --stage full

echo "PLAIN_PCA_COMPLETE_CAUSAL_FULL_JOB_PASS=true array_id=$IDX"
