#!/usr/bin/env bash
#SBATCH --job-name=rs17_requant
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/17_readout_sharing_grid/logs/requant_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/17_readout_sharing_grid/logs/requant_%A_%a.err
# Usage (via requant_submit.sh): sbatch --array=... requant.sbatch QUANTIZER "idx0 idx1 ..."
# Environment blocks are the frozen ones (stage2a sbatch for GPTQ, awq_formal_v1/env.sh, rtn_formal_v1/env.sh);
# the frozen quantization scripts run unmodified against the redirected registries.
set -euo pipefail
Q="$1"; read -r -a IDXS <<< "$2"; IDX="${IDXS[$SLURM_ARRAY_TASK_ID]}"
ROOT="/path/to/root"
WS="$ROOT/workspace"
MOD="$WS/revision_experiments_v1/17_readout_sharing_grid"
RW="$MOD/requant_ws"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
echo "quantizer=$Q index=$IDX job=$SLURM_JOB_ID"
case "$Q" in
  gptq)
    ENVS="$ROOT/envs"
    module purge; module load YOUR_ANACONDA_MODULE; module load YOUR_CUDA_MODULE
    source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENVS/.conda_gptq"
    source "$ROOT/private/hf_env.sh"
    export HF_HOME="$ROOT/hf" HF_DATASETS_CACHE="$ROOT/hf/datasets" TRANSFORMERS_CACHE="$ROOT/hf/hub" TMPDIR="$ROOT/tmp"
    export CUDA_HOME=/path/to/cuda-12.4.1; export CUDA_PATH="$CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    echo "frozen script sha256: $(sha256sum "$WS/src/fresh_quantize_gptq_w4a16.py" | cut -d' ' -f1)"
    python "$WS/src/fresh_quantize_gptq_w4a16.py" --workspace "$RW" --condition-index "$IDX" ;;
  awq)
    set +u; source "$WS/slurm/awq_formal_v1/env.sh"; set -u
    echo "frozen script sha256: $(sha256sum "$WS/src/fresh_quantize_awq_w4a16.py" | cut -d' ' -f1)"
    "$PY" "$WS/src/fresh_quantize_awq_w4a16.py" --workspace "$WS" --condition-index "$IDX" \
        --registry "$RW/registry/awq_formal_condition_registry.json" ;;
  rtn)
    set +u; source "$WS/slurm/rtn_formal_v1/env.sh"; set -u
    echo "frozen script sha256: $(sha256sum "$SRC/fresh_quantize_rtn_w4a16.py" | cut -d' ' -f1)"
    "$PY" "$SRC/fresh_quantize_rtn_w4a16.py" --condition-registry "$RW/registry/rtn_formal_condition_registry.json" \
        --condition-index "$IDX" ;;
  *) echo "bad quantizer $Q"; exit 2 ;;
esac
echo "RS17_REQUANT_PASS=true quantizer=$Q index=$IDX"
