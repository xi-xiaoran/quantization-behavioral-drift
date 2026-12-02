set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
ENVS="$ROOT/envs"

SRC="$WS/src/rtn_w4_formal_v1"
RTNF="$WS/rtn_formal_workspace_v1"
OUT="$WS/outputs/phase1_mechanism_rtn_w4_v1"

PY="$ENVS/.conda_awq/bin/python"

module purge
module load YOUR_ANACONDA_MODULE
module load YOUR_CUDA_MODULE

export HF_HOME="$ROOT/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

export RTN_TOKENIZER_DEPS="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

test -d "$RTN_TOKENIZER_DEPS"

export PYTHONPATH="$RTN_TOKENIZER_DEPS:$SRC:${PYTHONPATH:-}"
