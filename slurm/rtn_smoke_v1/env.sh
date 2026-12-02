set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
ENVS="$ROOT/envs"

RTNSRC="$WS/src/rtn_w4_v1"
RTNSM="$WS/rtn_smoke_workspace_v1"

PY="$ENVS/.conda_awq/bin/python"

module purge
module load YOUR_ANACONDA_MODULE
module load YOUR_CUDA_MODULE

export HF_HOME="$ROOT/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Needed later for Mistral tokenizer compatibility.
# RTN itself does NOT use AutoAWQ kernels/runtime.
export RTN_TOKENIZER_DEPS="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

if [ ! -d "$RTN_TOKENIZER_DEPS" ]; then
    echo "ERROR: tokenizer dependency overlay missing: $RTN_TOKENIZER_DEPS"
    exit 1
fi

export PYTHONPATH="$RTN_TOKENIZER_DEPS:$RTNSRC:${PYTHONPATH:-}"

echo "RTN_ENV_PASS=true"
