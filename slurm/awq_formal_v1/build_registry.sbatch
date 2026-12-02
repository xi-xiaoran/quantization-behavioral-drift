#!/usr/bin/env bash
set -euo pipefail

source /path/to/root/workspace/slurm/awq_formal_v1/env.sh

"$PY" "$SRC/awq_build_formal_registry.py" "$WS" "$AWF"
