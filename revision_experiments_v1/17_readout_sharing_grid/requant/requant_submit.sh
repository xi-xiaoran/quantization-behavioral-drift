#!/bin/bash
# Builds the redirected registries + plan, then submits one array per quantizer for the TODO conditions.
# Job IDs are written to logs/REQUANT_JOBIDS.txt (one "quantizer jobid" per line).
# Optional: RESV=NAME bash requant_submit.sh   (run inside a reservation)
set -euo pipefail
ROOT=/path/to/root
WS=$ROOT/workspace
MOD=$WS/revision_experiments_v1/17_readout_sharing_grid
PY=$ROOT/envs/.conda_gptq/bin/python
mkdir -p "$MOD/logs"
"$PY" "$MOD/requant/make_requant_plan.py"
NODES=$(sinfo -p YOUR_PARTITION -N -h -o '%N %G' | sort -u)
EXCL=$(echo "$NODES" | awk '$2 !~ /A100_80|H200_141/ {print $1}' | paste -sd,)
echo "excluded (not A100_80/H200): $EXCL"
: > "$MOD/logs/REQUANT_JOBIDS.txt"
for Q in gptq awq rtn; do
  IDXS=$(awk -F'\t' -v q="$Q" 'NR>1 && $1==q && $4=="TODO" {print $2}' "$MOD/requant_ws/REQUANT_PLAN.tsv" | paste -sd' ')
  [ -n "$IDXS" ] || { echo "$Q: nothing to do"; continue; }
  N=$(echo "$IDXS" | wc -w)
  case "$Q" in gptq) TL=04:00:00 ;; awq) TL=06:00:00 ;; rtn) TL=01:30:00 ;; esac
  RES=(); [ -n "${RESV:-}" ] && RES=(--reservation="$RESV")
  JID=$(sbatch --parsable --array=0-$((N-1))%5 --exclude="$EXCL" --time="$TL" "${RES[@]}" \
        "$MOD/requant/requant.sbatch" "$Q" "$IDXS")
  echo "$Q $JID" >> "$MOD/logs/REQUANT_JOBIDS.txt"
  echo "submitted $Q requant indices [$IDXS]: job $JID"
done
echo "saved to logs/REQUANT_JOBIDS.txt"
