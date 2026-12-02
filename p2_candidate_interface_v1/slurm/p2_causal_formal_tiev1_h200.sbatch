#!/usr/bin/env bash
#SBATCH --job-name=p2_causal_tiev1_full
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=23:30:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/p2_candidate_interface_v1/logs/causal_tiev1_full_%A_%a.out
#SBATCH --error=/path/to/root/workspace/p2_candidate_interface_v1/logs/causal_tiev1_full_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
PROJ="$ROOT/workspace"
OV="$PROJ/open_vocab_v1"
P2="$PROJ/p2_candidate_interface_v1"

GPTQPY="$ROOT/envs/.conda_gptq/bin/python"
AWQPY="$ROOT/envs/.conda_awq/bin/python"
OPT="$PROJ/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

CELL="$SLURM_ARRAY_TASK_ID"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Refuse formal execution unless the COMPLETE smoke gate exists and passed.
python3 - <<PY
import json
p="$P2/decisions/P2_COMPLETE_SMOKE_GATE_v1.json"
x=json.load(open(p))
assert x["status"]=="PASS"
assert x["decision"]=="FORMAL_FULL_ALLOWED"
PY

echo "=== P2 CAUSAL MULTI-K FORMAL ==="
echo "P2_CELL=$CELL"
date
hostname

if (( CELL >= 0 && CELL <= 9 )); then
    PYTHONPATH="$OV/mechanism_v1/src:${PYTHONPATH:-}" \
    "$GPTQPY" "$P2/src/p2_causal_formal_tiev1.py" \
      --p2-cell-index "$CELL" \
      --row-batch 8 \
      --method-batch 1

elif (( CELL >= 10 && CELL <= 24 )); then
    PYTHONPATH="$OPT:$OV/mechanism_v1/src:${PYTHONPATH:-}" \
    "$AWQPY" "$P2/src/p2_causal_formal_tiev1.py" \
      --p2-cell-index "$CELL" \
      --row-batch 8 \
      --method-batch 1

else
    echo "invalid P2 cell $CELL" >&2
    exit 90
fi
