#!/bin/bash
# Regenerates every generated table and figure of the paper from results/ (CPU only, about two minutes).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
for s in build_tables build_extra build_more stats18 build18 figs figs_extra; do
  echo "== $s"; python3 "$s.py" > "out/$s.log" 2>&1 || { tail -20 "out/$s.log"; exit 1; }
done
python3 check.py
