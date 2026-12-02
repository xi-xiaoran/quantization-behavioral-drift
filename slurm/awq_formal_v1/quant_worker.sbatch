#!/usr/bin/env bash
set -euo pipefail

source /path/to/root/workspace/slurm/awq_formal_v1/env.sh

IDX=$(
"$PY" - "$MAP" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
print(x["indices"][int(sys.argv[2])])
PY
)

"$PY" "$WS/src/fresh_quantize_awq_w4a16.py" \
  --workspace "$WS" \
  --condition-index "$IDX" \
  --registry "$AWF/registry/phase_awq_w4_formal_condition_registry_v1.json"
