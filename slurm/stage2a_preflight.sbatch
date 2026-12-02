#!/usr/bin/env bash
#SBATCH -J pfq_cfv1s2pre
#SBATCH -p large
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o /path/to/root/workspace/logs/%x_%j.out
#SBATCH -e /path/to/root/workspace/logs/%x_%j.err
set -euo pipefail
ROOT="/path/to/root"
PROJ="$ROOT/project"
ENVS="$ROOT/envs"
WS="$PROJ/confirmatory_generalization_v1"
module purge
module load YOUR_ANACONDA_MODULE
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/.conda_gptq"
export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export TMPDIR="$ROOT/tmp"
python "$WS/src/stage2a_preflight.py" --workspace "$WS" --hf-cache "$ROOT/hf" | tee "$WS/manifests/stage2a_preflight.log"
