#!/usr/bin/env bash
#SBATCH -J pfq_cfv1cal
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
export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"

ENV_OK=""
for ENV_PATH in \
  "$PROJ/.conda_efficientqat" \
  "$ROOT/envs/.conda_gptq"
do
  if [[ -x "$ENV_PATH/bin/python" ]] && "$ENV_PATH/bin/python" -c 'import datasets' >/dev/null 2>&1; then
    ENV_OK="$ENV_PATH"
    break
  fi
done
[[ -n "$ENV_OK" ]] || { echo "No known environment can import datasets" >&2; exit 2; }
echo "DATA_ENV=$ENV_OK"
conda activate "$ENV_OK"
python - <<'PYENV'
import datasets, sys
print("python=", sys.executable)
print("datasets=", datasets.__version__)
PYENV
python "$WS/src/build_frozen_calibration_sources.py" --workspace "$WS"
