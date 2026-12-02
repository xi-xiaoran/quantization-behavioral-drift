#!/bin/bash
#SBATCH -J pfq_cfv1p1smk
#SBATCH -p YOUR_PARTITION
#SBATCH --nodelist=NODE_H200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH -t 04:00:00
#SBATCH --exclude=NODE_V100
#SBATCH -o /path/to/root/workspace/logs/%x_%j.out
#SBATCH -e /path/to/root/workspace/logs/%x_%j.err
set -euo pipefail
ROOT=/path/to/root
WS=$ROOT/workspace
ENVS=$ROOT/envs
module purge
module load YOUR_ANACONDA_MODULE
module load YOUR_CUDA_MODULE
source "$ROOT/private/hf_env.sh"
cd "$WS"
"$ENVS/.conda_gptq/bin/python" "$WS/src/cfv1_smoke.py" --workspace "$WS" --rows-per-task 25
