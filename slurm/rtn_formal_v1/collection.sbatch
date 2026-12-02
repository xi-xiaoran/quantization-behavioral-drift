#!/usr/bin/env bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodelist=NODE_H200,NODE_A100,NODE_A100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --job-name=pfq_rtnC
#SBATCH --output=/path/to/root/workspace/logs/rtn_formal_v1/collect_%A_%a.out
#SBATCH --error=/path/to/root/workspace/logs/rtn_formal_v1/collect_%A_%a.err
#SBATCH --array=0-9%3

set -euo pipefail

source /path/to/root/workspace/slurm/rtn_formal_v1/env.sh

REG="$RTNF/registry/phase1_mechanism_pipeline_registry_v1.json"

TID=$(
"$PY" - "$REG" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
print(x["collection_targets"][int(sys.argv[2])]["target_id"])
PY
)

echo "COLLECTION_TARGET=$TID"

"$PY" "$SRC/cfv1_collect.py" \
    --workspace "$RTNF" \
    --target-id "$TID" \
    --batch-size 8 \
    --output-root "$OUT"
