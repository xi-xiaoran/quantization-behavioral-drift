#!/usr/bin/env bash
#SBATCH --job-name=ovm_summary
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/open_vocab_v1/mechanism_v1/logs/summary_%j.out
#SBATCH --error=/path/to/root/workspace/open_vocab_v1/mechanism_v1/logs/summary_%j.err
set -euo pipefail
ROOT=/path/to/root
OV=$ROOT/workspace/open_vocab_v1
PY=$ROOT/envs/.conda_gptq/bin/python
: "${OV_MODE:?OV_MODE required}"
export PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
$PY "$OV/mechanism_v1/src/ov_summarize.py" --mode "$OV_MODE"
