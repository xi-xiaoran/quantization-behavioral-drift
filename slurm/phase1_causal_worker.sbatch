#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH -t 36:00:00
#SBATCH --exclude=NODE_V100
#SBATCH -o /path/to/root/workspace/logs/%x_%A_%a.out
#SBATCH -e /path/to/root/workspace/logs/%x_%A_%a.err
set -euo pipefail
ROOT=/path/to/root
WS=${WS:-$ROOT/workspace}
ENVS=$ROOT/envs
module purge
module load YOUR_ANACONDA_MODULE
module load YOUR_CUDA_MODULE
source "$ROOT/private/hf_env.sh"
cd "$WS"
"$ENVS/.conda_gptq/bin/python" "$WS/src/cfv1_causal.py" --workspace "$WS" --target-map "$TARGET_MAP" --target-index "$SLURM_ARRAY_TASK_ID" --row-batch "${ROW_BATCH:-2}" --method-batch "${METHOD_BATCH:-8}"
