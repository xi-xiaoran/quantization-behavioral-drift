#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
RC="$WS/reviewer_controls_v1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/envs/.conda_gptq/bin/python"

test -d "$RC"
test -f "$RC/shared/SMOKE_FINAL_AUDIT.json"
test -x "$PY"

mkdir -p "$RC/formal_src" "$RC/formal_scripts" "$RC/slurm/formal_v1"
mkdir -p \
  "$RC/A_readout_geometry/intermediate/jacobian_cache" \
  "$RC/A_readout_geometry/results/raw" \
  "$RC/B_basis_sensitivity/bases/spectral_cache" \
  "$RC/B_basis_sensitivity/causal" \
  "$RC/C_full_vocab/collection" \
  "$RC/C_full_vocab/bases/native" \
  "$RC/C_full_vocab/causal" \
  "$RC/final_package/observed_tables"

cp -p "$HERE"/src/*.py "$RC/formal_src/"
cp -p "$HERE"/scripts/*.sh "$RC/formal_scripts/"
cp -p "$HERE"/slurm/*.sbatch "$RC/slurm/formal_v1/"
chmod +x "$RC/formal_scripts"/*.sh "$RC/slurm/formal_v1"/*.sbatch

export PYTHONPATH="$RC/formal_src:${PYTHONPATH:-}"

"$PY" -m py_compile "$RC/formal_src"/*.py
bash -n "$RC/formal_scripts/runtime_exec.sh"
for f in "$RC/slurm/formal_v1"/*.sbatch; do
  bash -n "$f"
done

"$PY" "$RC/formal_src/build_formal_registry.py"

# Dataset C was already frozen during the passing smoke. Formal work reuses
# exactly that byte-identical frozen test file.
test -f "$RC/C_full_vocab/dataset/MANIFEST.json"
test -f "$RC/C_full_vocab/dataset/frozen_eval_rows.jsonl"
"$PY" - <<'PY'
import json
from pathlib import Path
RC=Path("/path/to/root/workspace/reviewer_controls_v1")
m=json.load(open(RC/"C_full_vocab/dataset/MANIFEST.json"))
assert m["status"]=="PASS"
assert m["raw_sha256"]=="4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"
print("C_DATASET_FREEZE_IDENTITY_PASS=true rows=",m["n_rows"])
PY

{
  echo "# Formal source hashes"
  echo "# generated $(date -Is)"
  sha256sum "$RC"/formal_src/*.py "$RC"/formal_scripts/*.sh "$RC"/slurm/formal_v1/*.sbatch
} > "$RC/shared/FORMAL_CODE_SHA256.txt"

cat >> "$RC/HANDOFF.md" <<'EOF'

# Formal reviewer-control implementation v1

Installed formal worker tree:
- formal_src/
- formal_scripts/
- slurm/formal_v1/

Formal worker stages:
1. A FP local-readout Jacobian cache: 5 model jobs.
2. B spectral cache/materialization: 30 representation-target jobs.
3. C full-vocabulary collection: 30 target jobs.
4. C native cross-fit PCA: 5 model jobs.
5. A causal: 75 condition-layer cells.
6. B causal: 75 condition-layer cells, all 36 Cartesian basis configs.
7. C causal: 75 condition-layer cells.
8. observed summary + final raw-artifact audit.

Formal code hashes:
shared/FORMAL_CODE_SHA256.txt
EOF

echo "FORMAL_CODE_INSTALL_PASS=true"
