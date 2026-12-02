#!/usr/bin/env bash
#SBATCH --job-name=rcB_spec_formal
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --nodelist=NODE_A100
#SBATCH --output=/path/to/root/workspace/reviewer_controls_v1/B_basis_sensitivity/logs/formal_spec_%A_%a.out
#SBATCH --error=/path/to/root/workspace/reviewer_controls_v1/B_basis_sensitivity/logs/formal_spec_%A_%a.err
set -euo pipefail
ROOT="/path/to/root"
RC="$ROOT/workspace/reviewer_controls_v1"
"$RC/formal_scripts/runtime_exec.sh" gptq \
  "$RC/formal_src/b_spectral.py" \
  --target-index "$SLURM_ARRAY_TASK_ID"
