#!/usr/bin/env bash
#SBATCH --job-name=p2_rt_admit
#SBATCH --partition=YOUR_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodelist=NODE_L40S
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/root/workspace/p2_candidate_interface_v1/logs/l40s_runtime_%j.out
#SBATCH --error=/path/to/root/workspace/p2_candidate_interface_v1/logs/l40s_runtime_%j.err

set -euo pipefail

: "${CELL_INDEX:?CELL_INDEX required}"
: "${QUANTIZER:?QUANTIZER required}"

ROOT="/path/to/root"
PROJ="$ROOT/workspace"
OV="$PROJ/open_vocab_v1"
P2="$PROJ/p2_candidate_interface_v1"

GPTQPY="$ROOT/envs/.conda_gptq/bin/python"
AWQPY="$ROOT/envs/.conda_awq/bin/python"
OPT="$PROJ/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== P2 L40S RUNTIME ADMISSION ==="
echo "CELL_INDEX=$CELL_INDEX QUANTIZER=$QUANTIZER"
date
hostname
nvidia-smi --query-gpu=index,name,memory.total,driver_version \
  --format=csv,noheader

case "$QUANTIZER" in
  gptq)
    PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}" \
    "$GPTQPY" "$P2/src/l40s_runtime_admission.py" \
      --cell-index "$CELL_INDEX" \
      --side q \
      --load-quantizer gptq
    ;;

  awq|rtn)
    PYTHONPATH="$OPT:$OV/mechanism_v1/src:${PYTHONPATH:-}" \
    "$AWQPY" "$P2/src/l40s_runtime_admission.py" \
      --cell-index "$CELL_INDEX" \
      --side q \
      --load-quantizer "$QUANTIZER"
    ;;

  *)
    echo "unsupported quantizer: $QUANTIZER" >&2
    exit 92
    ;;
esac

# Frozen unique FP provenance: GPTQ runtime + model GPTQ-C4 anchor.
PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}" \
"$GPTQPY" "$P2/src/l40s_runtime_admission.py" \
  --cell-index "$CELL_INDEX" \
  --side fp \
  --load-quantizer gptq

echo "P2_L40S_RUNTIME_CELL_PASS=true CELL=$CELL_INDEX QZ=$QUANTIZER"
