#!/usr/bin/env bash
#SBATCH --job-name=rcA_readout_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/reviewer_controls_v1/A_readout_geometry/logs/smoke_%j.out
#SBATCH --error=/path/to/root/workspace/reviewer_controls_v1/A_readout_geometry/logs/smoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
RC="$WS/reviewer_controls_v1"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1

PY="/path/to/root/envs/.conda_gptq/bin/python"

echo "PY=$PY"
echo "HOST=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PY" \
  "$RC/A_readout_geometry/src/a_readout_smoke.py"
