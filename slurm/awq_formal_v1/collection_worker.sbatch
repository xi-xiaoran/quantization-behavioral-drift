#!/usr/bin/env bash
set -euo pipefail

source /path/to/root/workspace/slurm/awq_formal_v1/env.sh

TARGET=$(
"$PY" - "$MAP" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
print(x["targets"][int(sys.argv[2])])
PY
)

"$PY" "$SRC/cfv1_collect.py" \
  --workspace "$AWF" \
  --target-id "$TARGET" \
  --batch-size 1 \
  --output-root "$OUT"
