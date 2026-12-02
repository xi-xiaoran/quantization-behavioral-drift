#!/usr/bin/env bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodelist=NODE_H200,NODE_A100,NODE_A100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --job-name=pfq_rtnB
#SBATCH --output=/path/to/root/workspace/logs/rtn_formal_v1/basis_%A_%a.out
#SBATCH --error=/path/to/root/workspace/logs/rtn_formal_v1/basis_%A_%a.err
#SBATCH --array=0-9%3

set -euo pipefail

source /path/to/root/workspace/slurm/rtn_formal_v1/env.sh

REG="$RTNF/registry/phase1_mechanism_pipeline_registry_v1.json"

TID=$(
"$PY" - "$REG" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
print(x["basis_targets"][int(sys.argv[2])]["target_id"])
PY
)

echo "BASIS_TARGET=$TID"

"$PY" "$SRC/cfv1_fit_basis.py" \
    --workspace "$RTNF" \
    --target-id "$TID" \
    --input-root "$OUT" \
    --output-root "$OUT"
