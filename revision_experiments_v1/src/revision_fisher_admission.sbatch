#!/bin/bash
#SBATCH --job-name=revfish_ad
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/revision_fisher_admission_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/revision_fisher_admission_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"
OV="$WS/open_vocab_v1"

GPTQPY="$ROOT/envs/.conda_gptq/bin/python"
AWQPY="$ROOT/envs/.conda_awq/bin/python"
OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

MODULE="${REV_MODULE:?REV_MODULE missing}"

if [[ "$MODULE" == "fisher_random" ]]; then
  REG="$NEW/03_fisher_random/FISHER_RANDOM_CAUSAL_FORMAL_REGISTRY.tsv"
elif [[ "$MODULE" == "fisher_mc" ]]; then
  REG="$NEW/04_fisher_mc_seed/FISHER_MC_CAUSAL_FORMAL_REGISTRY.tsv"
else
  echo "bad module=$MODULE" >&2
  exit 80
fi

QZ=$(
  awk -F '\t' -v id="$SLURM_ARRAY_TASK_ID" \
    'NR>1 && $1==id {print $5}' "$REG"
)

if [[ -z "$QZ" ]]; then
  echo "registry quantizer lookup failed" >&2
  exit 81
fi

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

BASEPYTHONPATH="$OV/mechanism_v1/src"

if [[ "$QZ" == "gptq" ]]; then
  PY="$GPTQPY"
  export PYTHONPATH="$BASEPYTHONPATH:${PYTHONPATH:-}"
else
  PY="$AWQPY"
  export PYTHONPATH="$OPT:$BASEPYTHONPATH:${PYTHONPATH:-}"
fi

echo "module=$MODULE"
echo "array_id=$SLURM_ARRAY_TASK_ID"
echo "quantizer=$QZ"
echo "python=$PY"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"

"$PY" "$NEW/src/revision_fisher_control_causal.py" \
  --module "$MODULE" \
  --array-id "$SLURM_ARRAY_TASK_ID"

echo "REVISION_FISHER_ADMISSION_TASK_PASS=true"
