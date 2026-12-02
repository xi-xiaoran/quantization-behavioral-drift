#!/usr/bin/env bash
set -euo pipefail

source /path/to/root/workspace/slurm/awq_formal_v1/env.sh

"$PY" "$SRC/cfv1_aggregate.py" \
  --workspace "$AWF" \
  --input-root "$OUT" \
  --output-root "$OUT"
