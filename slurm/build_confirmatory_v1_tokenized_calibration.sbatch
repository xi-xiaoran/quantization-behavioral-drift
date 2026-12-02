#!/usr/bin/env bash
#SBATCH -J pfq_cfv1tok
#SBATCH -p large
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /path/to/root/workspace/logs/%x_%j.out
#SBATCH -e /path/to/root/workspace/logs/%x_%j.err

set -euo pipefail
ROOT="/path/to/root"
PROJ="$ROOT/project"
WS="$PROJ/confirmatory_generalization_v1"

module purge
module load YOUR_ANACONDA_MODULE
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PROJ/.conda_efficientqat"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TRANSFORMERS_CACHE="$ROOT/hf/hub"

python "$WS/src/build_confirmatory_v1_tokenized_calibration.py" \
  --workspace "$WS" \
  --hf-cache "$ROOT/hf" \
  | tee "$WS/manifests/stage1_tokenized_calibration_build.log"
