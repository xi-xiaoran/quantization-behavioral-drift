#!/bin/bash
#SBATCH --job-name=ov1_o1repair
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/open_vocab_v1/logs/O1_repair_%A_%a.out
#SBATCH --error=/path/to/root/workspace/open_vocab_v1/logs/O1_repair_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
OV="$WS/open_vocab_v1"

IDX="${SLURM_ARRAY_TASK_ID}"

OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

QNAME="$(
python3 - "$OV/registry/OPEN_VOCAB_COLLECTION_REGISTRY_v1.json" "$IDX" <<'PY'
import json
import sys
x = json.load(open(sys.argv[1]))
print(x["targets"][int(sys.argv[2])]["quantizer"])
PY
)"

TARGET_ID="$(
python3 - "$OV/registry/OPEN_VOCAB_COLLECTION_REGISTRY_v1.json" "$IDX" <<'PY'
import json
import sys
x = json.load(open(sys.argv[1]))
print(x["targets"][int(sys.argv[2])]["target_id"])
PY
)"

case "$QNAME" in
    gptq)
        PY="$ROOT/envs/.conda_gptq/bin/python"
        ;;
    awq|rtn)
        PY="$ROOT/envs/.conda_awq/bin/python"
        export PYTHONPATH="$OPT:${PYTHONPATH:-}"
        ;;
    *)
        echo "UNKNOWN_QUANTIZER=$QNAME"
        exit 92
        ;;
esac

echo "============================================================"
echo "HOST=$(hostname)"
echo "INDEX=$IDX"
echo "TARGET_ID=$TARGET_ID"
echo "QUANTIZER=$QNAME"
echo "PY=$PY"
echo "PYTHONPATH=${PYTHONPATH:-}"
echo "============================================================"

nvidia-smi \
  --query-gpu=name,memory.total \
  --format=csv,noheader

"$PY" \
  "$OV/src/ov_collection.py" \
  --target-index "$IDX" \
  --batch-size 8
