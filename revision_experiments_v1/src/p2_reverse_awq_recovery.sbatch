#!/bin/bash
#SBATCH --job-name=p2rev_awq
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --array=10-19%2
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/p2_reverse_awq_recovery_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/p2_reverse_awq_recovery_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
OV="$WS/open_vocab_v1"
NEW="$WS/revision_experiments_v1"

AWQPY="$ROOT/envs/.conda_awq/bin/python"
OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

export PYTHONPATH="$OPT:$OV/mechanism_v1/src:${PYTHONPATH:-}"

echo "============================================================"
echo "P2 REVERSE AWQ ENVIRONMENT RECOVERY"
echo "============================================================"
echo "array_task=$SLURM_ARRAY_TASK_ID"
echo "python=$AWQPY"
echo "PYTHONPATH=$PYTHONPATH"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"

"$AWQPY" - <<'PY'
import sys
import awq
import torch
import transformers

print("AWQ_IMPORT_PRECHECK=true")
print("PYTHON=",sys.executable)
print("AWQ_MODULE=",awq.__file__)
print("AWQ_VERSION=",getattr(awq,"__version__","UNKNOWN"))
print("TORCH=",torch.__version__)
print("TRANSFORMERS=",transformers.__version__)
PY

"$AWQPY" "$NEW/src/p2_reverse_formal.py" \
  --p2-cell-index "$SLURM_ARRAY_TASK_ID" \
  --row-batch 8 \
  --method-batch 1

echo "P2_REVERSE_AWQ_RECOVERY_TASK_PASS=true"
