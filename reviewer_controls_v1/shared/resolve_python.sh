#!/usr/bin/env bash
set -euo pipefail

PY="/path/to/root/envs/.conda_gptq/bin/python"

if [[ ! -x "$PY" ]]; then
    echo "Frozen Python runtime missing: $PY" >&2
    exit 2
fi

mods=("$@")

# Module imports may print informational messages.
# Suppress them so stdout contains ONLY the executable path.
"$PY" - "${mods[@]}" >/dev/null 2>&1 <<'PY'
import importlib
import sys

for name in sys.argv[1:]:
    importlib.import_module(name)
PY

printf '%s\n' "$PY"
