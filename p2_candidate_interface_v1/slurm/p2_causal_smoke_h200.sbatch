#!/usr/bin/env bash
#SBATCH --job-name=p2_causal_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/p2_candidate_interface_v1/logs/causal_smoke_%A_%a.out
#SBATCH --error=/path/to/root/workspace/p2_candidate_interface_v1/logs/causal_smoke_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
PROJ="$ROOT/workspace"
OV="$PROJ/open_vocab_v1"
P2="$PROJ/p2_candidate_interface_v1"

GPTQPY="$ROOT/envs/.conda_gptq/bin/python"
AWQPY="$ROOT/envs/.conda_awq/bin/python"
OPT="$PROJ/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

CELLS=(6 16 23)
CELL="${CELLS[$SLURM_ARRAY_TASK_ID]}"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== P2 CAUSAL MULTI-K SMOKE ==="
echo "ARRAY=$SLURM_ARRAY_TASK_ID P2_CELL=$CELL"
date
hostname

case "$CELL" in
  6)
    PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}" \
    "$GPTQPY" "$P2/src/p2_causal_smoke.py" \
      --p2-cell-index "$CELL" \
      --row-batch 8 \
      --method-batch 1
    ;;

  16|23)
    PYTHONPATH="$OPT:$OV/mechanism_v1/src:${PYTHONPATH:-}" \
    "$AWQPY" "$P2/src/p2_causal_smoke.py" \
      --p2-cell-index "$CELL" \
      --row-batch 8 \
      --method-batch 1
    ;;

  *)
    echo "unexpected smoke P2 cell: $CELL" >&2
    exit 90
    ;;
esac
