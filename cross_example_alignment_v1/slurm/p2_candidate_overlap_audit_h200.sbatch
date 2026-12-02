#!/bin/bash
#SBATCH --job-name=cea_pairaudit
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/cross_example_alignment_v1/logs/cea_pairaudit_%j.out
#SBATCH --error=/path/to/root/workspace/cross_example_alignment_v1/logs/cea_pairaudit_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
OUT="$WS/cross_example_alignment_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"

nvidia-smi --query-gpu=name --format=csv,noheader

"$PY" "$OUT/src/p2_candidate_overlap_audit.py"
