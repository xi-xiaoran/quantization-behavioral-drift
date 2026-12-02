#!/bin/bash
#SBATCH --job-name=cea_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/cross_example_alignment_v1/logs/cea_smoke_%j.out
#SBATCH --error=/path/to/root/workspace/cross_example_alignment_v1/logs/cea_smoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
OUT="$WS/cross_example_alignment_v1"
P2="$WS/p2_candidate_interface_v1"

PY="$ROOT/envs/.conda_gptq/bin/python"
WORKER="$OUT/src/alignment_worker.py"

echo "HOST=$(hostname)"
echo "JOB=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PY" "$WORKER" \
  --kind fixed \
  --model-tag llama31_8b_instruct \
  --output "$OUT/results/smoke_fixed_llama31.pt"

"$PY" "$WORKER" \
  --kind p2 \
  --p2-manifest "$P2/fisher/full/gptq/gptq-w4a16-g128__llama31_8b_instruct__calib-c4_v1/manifest.json" \
  --output "$OUT/results/smoke_p2_cell0.pt"

echo "CROSS_EXAMPLE_ALIGNMENT_SMOKE_COMPLETE=true"
