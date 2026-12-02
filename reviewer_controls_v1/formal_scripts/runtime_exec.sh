#!/usr/bin/env bash
set -euo pipefail

QZ="$1"
shift

ROOT="/path/to/root"
WS="$ROOT/workspace"
RC="$WS/reviewer_controls_v1"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1

case "$QZ" in
  gptq)
    PY="$ROOT/envs/.conda_gptq/bin/python"
    ;;
  awq)
    # Reuse the exact formal AWQ runtime setup.
    source "$WS/slurm/awq_formal_v1/env.sh"
    # env.sh freezes the formal AWQ interpreter in $PY.
    # Preserve it instead of replacing it with module/system python.
    PY="${PY:-${PYTHON:-$(command -v python)}}"
    ;;
  rtn)
    # Reuse the exact formal RTN runtime setup.
    source "$WS/slurm/rtn_formal_v1/env.sh"
    # env.sh freezes the formal RTN interpreter in $PY.
    # Preserve it instead of replacing it with module/system python.
    PY="${PY:-${PYTHON:-$(command -v python)}}"
    ;;
  *)
    echo "Unknown quantizer: $QZ" >&2
    exit 2
    ;;
esac

if [[ ! -x "$PY" ]]; then
  echo "Python runtime is not executable: $PY" >&2
  exit 3
fi

echo "RC_RUNTIME_QUANTIZER=$QZ"
echo "RC_RUNTIME_PYTHON=$PY"
"$PY" --version
exec "$PY" "$@"
