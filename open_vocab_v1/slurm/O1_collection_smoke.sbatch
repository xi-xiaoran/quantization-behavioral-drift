#!/bin/bash
#SBATCH --job-name=ov1_collect_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/open_vocab_v1/logs/O1_collection_smoke_%j.out
#SBATCH --error=/path/to/root/workspace/open_vocab_v1/logs/O1_collection_smoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
OV="$WS/open_vocab_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "HOST=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

nvidia-smi \
  --query-gpu=name,memory.total \
  --format=csv,noheader

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

case "$GPU_NAME" in
    *H200*|*A100*)
        ;;
    *)
        echo "UNSUPPORTED_GPU=$GPU_NAME"
        exit 91
        ;;
esac

"$PY" \
  "$OV/src/ov_collection_smoke.py"
