#!/bin/bash
#SBATCH --job-name=cea_summary
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/cross_example_alignment_v1/logs/cea_summary_%j.out
#SBATCH --error=/path/to/root/workspace/cross_example_alignment_v1/logs/cea_summary_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
OUT="$WS/cross_example_alignment_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"

echo "HOST=$(hostname)"
echo "JOB=$SLURM_JOB_ID"

nvidia-smi \
  --query-gpu=name,memory.total \
  --format=csv,noheader

"$PY" "$OUT/src/final_summary.py"

echo "CEA_FINAL_SUMMARY_SBATCH_COMPLETE=true"
