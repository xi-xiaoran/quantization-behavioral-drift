#!/usr/bin/env bash
#SBATCH --job-name=rcB_basis_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/reviewer_controls_v1/B_basis_sensitivity/logs/smoke_%j.out
#SBATCH --error=/path/to/root/workspace/reviewer_controls_v1/B_basis_sensitivity/logs/smoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
RC="$WS/reviewer_controls_v1"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export PYTHONNOUSERSITE=1

PY="$("$RC/shared/resolve_python.sh" torch numpy)"

echo "PY=$PY"
echo "HOST=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PY" \
  "$RC/B_basis_sensitivity/src/b_basis_smoke.py"
