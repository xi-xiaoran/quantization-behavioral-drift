#!/usr/bin/env bash
#SBATCH --job-name=rcC_native_formal
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --nodelist=NODE_A100
#SBATCH --output=/path/to/root/workspace/reviewer_controls_v1/C_full_vocab/logs/formal_native_%A_%a.out
#SBATCH --error=/path/to/root/workspace/reviewer_controls_v1/C_full_vocab/logs/formal_native_%A_%a.err
set -euo pipefail
ROOT="/path/to/root"
RC="$ROOT/workspace/reviewer_controls_v1"
"$RC/formal_scripts/runtime_exec.sh" gptq \
  "$RC/formal_src/c_native_basis.py" \
  --model-index "$SLURM_ARRAY_TASK_ID"
