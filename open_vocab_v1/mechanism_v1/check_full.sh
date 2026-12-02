#!/usr/bin/env bash
set -euo pipefail
ROOT=/path/to/root
M=$ROOT/workspace/open_vocab_v1/mechanism_v1
J=$M/shared/FULL_DAG_JOBIDS.txt
cat "$J"
# shellcheck disable=SC1090
source "$J"
echo '=== queue ==='; squeue -u "$USER" || true
echo '=== errors for this full DAG only ==='
FILES=(
  "$M/logs/basis_${BASIS}_"*.out "$M/logs/basis_${BASIS}_"*.err
  "$M/logs/fisher_${FISHER}_"*.out "$M/logs/fisher_${FISHER}_"*.err
  "$M/logs/causal_${CAUSAL}_"*.out "$M/logs/causal_${CAUSAL}_"*.err
  "$M/logs/A_${A}_"*.out "$M/logs/A_${A}_"*.err
  "$M/logs/summary_${SUMMARY}.out" "$M/logs/summary_${SUMMARY}.err"
)
grep -EH 'Traceback|RuntimeError|CUDA out of memory|Killed|FAILED|Error:|ImportError|ValueError' "${FILES[@]}" 2>/dev/null || true
echo '=== final gates ==='
grep -EH 'UNIFIED_E1_E6_A_B_FULL_PASS|OPEN_VOCAB_MECHANISM_SUMMARY_PASS' "${FILES[@]}" 2>/dev/null | tail -40 || true
if [[ -f "$M/audits/ZERO_GAP_FULL.json" ]]; then echo '=== zero-gap ==='; cat "$M/audits/ZERO_GAP_FULL.json"; fi
if [[ -f "$M/shared/open_vocab_mechanism_full_scientific_results.tar.gz" ]]; then echo '=== package ==='; ls -lh "$M/shared/open_vocab_mechanism_full_scientific_results.tar.gz"; sha256sum "$M/shared/open_vocab_mechanism_full_scientific_results.tar.gz"; fi
