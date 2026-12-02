#!/bin/bash
# Usage: bash submit.sh smoke|full [afterok-deps colon-separated|-] [array-spec|-] [reservation|-]
#   array-spec = registry job indices, e.g. 0-69 or 0-18,22-60  (default: all jobs)
# One array task per registry job (cells sharing one FP/perturbed model pair); A100_80/H200 only.
# Each submitted ID is APPENDED to logs/<STAGE>_JOBID.txt (one per line); next.sh reads all lines.
# Workers skip cells that already have a PASS summary, so resubmitting only redoes the rest.
set -euo pipefail
STAGE="${1:?usage: submit.sh smoke|full [dep] [array] [resv]}"
DEP="${2:--}"; ARR="${3:--}"; RESV="${4:--}"
MOD=/path/to/root/workspace/revision_experiments_v1/18_decision_aware_bases
case "$STAGE" in smoke) TL=01:30:00; CONC=10 ;; full) TL=20:00:00; CONC=12 ;; *) echo "stage must be smoke|full"; exit 2 ;; esac
NJOB=$(awk -F'\t' 'NR>1 {print $2}' "$MOD/protocol/RS18_CELL_REGISTRY_v1.tsv" | sort -n | tail -1)
[ "$ARR" = - ] && ARR="0-$NJOB"
NODES=$(sinfo -p YOUR_PARTITION -N -h -o '%N %G' | sort -u)
EXCL=$(echo "$NODES" | awk '$2 !~ /A100_80|H200_141/ {print $1}' | paste -sd,)
echo "excluded (not A100_80/H200): $EXCL"
OPT=()
[ "$DEP" != - ] && [ -n "$DEP" ] && OPT+=(--dependency="afterok:$DEP" --kill-on-invalid-dep=yes)
[ "$RESV" != - ] && OPT+=(--reservation="$RESV")
JID=$(sbatch --parsable --job-name="rs18_$STAGE" --array="$ARR"%"$CONC" --exclude="$EXCL" --time="$TL" \
      "${OPT[@]}" "$MOD/slurm/rs18.sbatch" "$STAGE")
echo "$JID" >> "$MOD/logs/${STAGE^^}_JOBID.txt"
echo "submitted $STAGE jobs [$ARR]: $JID ${OPT[*]}  (appended to logs/${STAGE^^}_JOBID.txt)"
