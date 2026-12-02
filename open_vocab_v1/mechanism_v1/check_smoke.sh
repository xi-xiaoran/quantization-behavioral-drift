#!/usr/bin/env bash
set -euo pipefail
ROOT=/path/to/root
M=$ROOT/workspace/open_vocab_v1/mechanism_v1
J=$M/shared/SMOKE_DAG_JOBIDS.txt
cat "$J"
# shellcheck disable=SC1090
source "$J"
echo '=== queue ==='; squeue -u "$USER" || true
echo '=== errors for this smoke DAG only ==='
FILES=(
  "$M/logs/basis_${BASIS}_"*.out "$M/logs/basis_${BASIS}_"*.err
  "$M/logs/fisher_${FISHER}_"*.out "$M/logs/fisher_${FISHER}_"*.err
  "$M/logs/causal_${CAUSAL}_"*.out "$M/logs/causal_${CAUSAL}_"*.err
  "$M/logs/A_${A}_"*.out "$M/logs/A_${A}_"*.err
  "$M/logs/summary_${SUMMARY}.out" "$M/logs/summary_${SUMMARY}.err"
)
grep -EH 'Traceback|RuntimeError|CUDA out of memory|Killed|FAILED|Error:|ImportError|ValueError' "${FILES[@]}" 2>/dev/null || true
echo '=== gates ==='
grep -EH 'UNIFIED_E1_E6_A_B_SMOKE_PASS|OPEN_VOCAB_MECHANISM_SUMMARY_PASS|BASIS_PASS|FISHER_PASS|CAUSAL_E3_E6_B_PASS|A_FISHER_CAUSAL_PASS' "${FILES[@]}" 2>/dev/null | tail -120 || true
if [[ -f "$M/audits/ZERO_GAP_SMOKE.json" ]]; then echo '=== zero-gap ==='; cat "$M/audits/ZERO_GAP_SMOKE.json"; fi
