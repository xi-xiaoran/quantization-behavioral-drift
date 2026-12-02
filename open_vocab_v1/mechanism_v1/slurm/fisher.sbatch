#!/usr/bin/env bash
#SBATCH --job-name=ovm_fisher
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=23:30:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/open_vocab_v1/mechanism_v1/logs/fisher_%A_%a.out
#SBATCH --error=/path/to/root/workspace/open_vocab_v1/mechanism_v1/logs/fisher_%A_%a.err
set -euo pipefail
ROOT=/path/to/root
OV=$ROOT/workspace/open_vocab_v1
PY=$ROOT/envs/.conda_gptq/bin/python
: "${OV_MODE:?OV_MODE required}"
export HF_HOME=$ROOT/hf
export HF_DATASETS_CACHE=$ROOT/hf/datasets
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
$PY "$OV/mechanism_v1/src/ov_fisher.py" --mode "$OV_MODE" --model-index "$SLURM_ARRAY_TASK_ID" --row-batch 4
