set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
ENVS="$ROOT/envs"

AWF="$WS/awq_formal_workspace_v1"
SRC="$WS/src/awq_w4_v1"
OUT="$WS/outputs/phase1_mechanism_awq_w4_v1"

PY="$ENVS/.conda_awq/bin/python"

module purge
module load YOUR_ANACONDA_MODULE
module load YOUR_CUDA_MODULE

export HF_HOME="$ROOT/hf"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_EXTENSIONS_DIR="$ROOT/.cache/torch_extensions_awq"
export TMPDIR="$ROOT/tmp"
export AWQ_TOKENIZER_DEPS="$AWF/runtime/tokenizer_optional_deps_v1"
export PYTHONPATH="$AWQ_TOKENIZER_DEPS:$SRC:${PYTHONPATH:-}"

mkdir -p "$OUT" "$ROOT/tmp"
