#!/usr/bin/env bash
set -u

ROOT="/path/to/root"
WS="$ROOT/workspace"
RC="$WS/reviewer_controls_v1"

echo "============================================================"
echo "FORMAL JOB IDS"
echo "============================================================"
cat "$RC/shared/FORMAL_JOBS.json" 2>/dev/null || true

echo
echo "============================================================"
echo "MY QUEUE"
echo "============================================================"
squeue -u "$USER" -o "%.18i %.12P %.28j %.8T %.10M %.6D %R" || true

echo
echo "============================================================"
echo "RECENT REVIEWER-CONTROL FAILURES"
echo "============================================================"
grep -RHE \
  'Traceback|RuntimeError|AssertionError|CUDA out of memory|Killed|FAILED|Error:' \
  "$RC/A_readout_geometry/logs" \
  "$RC/B_basis_sensitivity/logs" \
  "$RC/C_full_vocab/logs" \
  "$RC/final_package" \
  2>/dev/null | tail -120 || true

echo
echo "============================================================"
echo "PASS MANIFEST COUNTS"
echo "============================================================"
python3 - <<'PY'
import json
from pathlib import Path
RC=Path("/path/to/root/workspace/reviewer_controls_v1")
checks={
"A_jacobian": RC/"A_readout_geometry/intermediate/jacobian_cache",
"A_causal": RC/"A_readout_geometry/results/raw",
"B_spectral": RC/"B_basis_sensitivity/bases/spectral_cache",
"B_causal": RC/"B_basis_sensitivity/causal",
"C_collection": RC/"C_full_vocab/collection",
"C_native": RC/"C_full_vocab/bases/native",
"C_causal": RC/"C_full_vocab/causal",
}
for k,root in checks.items():
    n=0; bad=0
    for p in root.glob("**/manifest.json") if root.exists() else []:
        try:
            x=json.load(open(p))
            n += int(x.get("status")=="PASS")
            bad += int(x.get("status")!="PASS")
        except Exception:
            bad += 1
    print(f"{k:14s} PASS={n} BAD={bad}")
print("raw_audit_exists=", (RC/"final_package/FORMAL_RAW_COMPLETE_AUDIT.json").exists())
PY
