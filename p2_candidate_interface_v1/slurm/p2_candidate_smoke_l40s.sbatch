#!/usr/bin/env bash
#SBATCH --job-name=p2_cand_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodelist=NODE_L40S
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/root/workspace/p2_candidate_interface_v1/logs/p2_candidate_smoke_%j.out
#SBATCH --error=/path/to/root/workspace/p2_candidate_interface_v1/logs/p2_candidate_smoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
PROJ="$ROOT/workspace"
OV="$PROJ/open_vocab_v1"
P2="$PROJ/p2_candidate_interface_v1"
PY="$ROOT/envs/.conda_gptq/bin/python"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}"

echo "=== P2 CANDIDATE SCIENTIFIC SMOKE ==="
date
hostname
nvidia-smi --query-gpu=index,name,memory.total,driver_version \
  --format=csv,noheader

"$PY" "$P2/src/p2_candidate_smoke.py" \
  --cell-index 20
