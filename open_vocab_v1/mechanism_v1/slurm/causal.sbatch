#!/usr/bin/env bash
#SBATCH --job-name=ovm_causal
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=23:30:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/open_vocab_v1/mechanism_v1/logs/causal_%A_%a.out
#SBATCH --error=/path/to/root/workspace/open_vocab_v1/mechanism_v1/logs/causal_%A_%a.err
set -euo pipefail
ROOT=/path/to/root
OV=$ROOT/workspace/open_vocab_v1
: "${OV_MODE:?OV_MODE required}"
IDX=$SLURM_ARRAY_TASK_ID
QZ=$(python3 - "$OV/mechanism_v1/registry/OPEN_VOCAB_MECHANISM_REGISTRY_v1.json" "$IDX" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]));print(x['cells'][int(sys.argv[2])]['quantizer'])
PY
)
case "$QZ" in
  gptq) PY=$ROOT/envs/.conda_gptq/bin/python ;;
  awq|rtn) PY=$ROOT/envs/.conda_awq/bin/python; OPT=$ROOT/workspace/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1; export PYTHONPATH="$OPT:${PYTHONPATH:-}" ;;
  *) echo "UNKNOWN_QZ=$QZ"; exit 92;;
esac
export HF_HOME=$ROOT/hf
export HF_DATASETS_CACHE=$ROOT/hf/datasets
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
$PY "$OV/mechanism_v1/src/ov_causal.py" --mode "$OV_MODE" --cell-index "$IDX" --row-batch 8 --method-batch 1
