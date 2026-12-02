#!/bin/bash
#SBATCH --job-name=p5_pack
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=23:30:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/p5_packed_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/p5_packed_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"

export P5_PACK_ID="$SLURM_ARRAY_TASK_ID"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo "P5 PACKED FORMAL"
echo "============================================================"
echo "job=$SLURM_JOB_ID"
echo "pack=$P5_PACK_ID"
echo "host=$(hostname)"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"
echo "start=$(date -Is)"

"$PY" "$NEW/src/p5_packed_driver.py" \
  --pack-id "$P5_PACK_ID"

echo "end=$(date -Is)"
echo "P5_PACKED_FORMAL_TASK_PASS=true"
