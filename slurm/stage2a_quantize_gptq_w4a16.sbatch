#!/usr/bin/env bash
#SBATCH -J pfq_cfv1gptq
#SBATCH -p YOUR_PARTITION
#SBATCH --nodelist=NODE_H200
#SBATCH --array=0-9%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH -t 12:00:00
#SBATCH --exclude=NODE_V100
#SBATCH -o /path/to/root/workspace/logs/%x_%A_%a.out
#SBATCH -e /path/to/root/workspace/logs/%x_%A_%a.err
set -euo pipefail
ROOT="/path/to/root"
PROJ="$ROOT/project"
ENVS="$ROOT/envs"
WS="$PROJ/confirmatory_generalization_v1"
module purge
module load YOUR_ANACONDA_MODULE
module load YOUR_CUDA_MODULE
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/.conda_gptq"
source "$ROOT/private/hf_env.sh"
export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export TMPDIR="$ROOT/tmp"
export CUDA_HOME=/path/to/cuda-12.4.1
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python "$WS/src/fresh_quantize_gptq_w4a16.py" --workspace "$WS" --condition-index "$SLURM_ARRAY_TASK_ID"
