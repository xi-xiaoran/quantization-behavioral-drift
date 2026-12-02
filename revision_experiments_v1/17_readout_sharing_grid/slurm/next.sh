#!/bin/bash
# One command for every step. Reads job IDs from logs/*_JOBID*.txt, never asks you to type one.
#   bash next.sh          -> status + whatever the next step is (requant -> smoke -> report)
#   bash next.sh full     -> submit the full run (after the smoke report was reviewed)
set -euo pipefail
ROOT=/path/to/root
MOD=$ROOT/workspace/revision_experiments_v1/17_readout_sharing_grid
PY=$ROOT/envs/.conda_gptq/bin/python
L=$MOD/logs; mkdir -p "$L"; cd "$MOD"

unfinished() { for j in "$@"; do [ -n "$(squeue -h -j "$j" -o %i 2>/dev/null)" ] && echo "$j"; done; true; }
summ() { for j in "$@"; do echo "-- $j"; sacct -X -n -j "$j" -o State%14 | sort | uniq -c; done; }
ids() { [ -f "$1" ] && awk '{print $NF}' "$1" | paste -sd' ' || true; }
pack() {  # stage
  local S=$1 T="$MOD/rs17_${1}_$(date +%m%d_%H%M).tar.gz"
  "$PY" "$MOD/tools/report.py" "$S" > /dev/null
  if [ "$S" = full ]; then find "$S" \( -name summary.json -o -name causal.pt \) > "$L/pack_list.txt"
  else find "$S" -name summary.json > "$L/pack_list.txt"; fi
  grep -l -E "Error|Traceback|FAILED|CANCELLED" "$L"/rs17_rs17_"$S"_*.err "$L"/rs17_rs17_"$S"_*.out 2>/dev/null >> "$L/pack_list.txt" || true
  echo "logs/${S}_report.txt" >> "$L/pack_list.txt"
  [ -f requant_ws/REQUANT_PLAN.tsv ] && echo requant_ws/REQUANT_PLAN.tsv >> "$L/pack_list.txt"
  sed -i "s#^$MOD/##" "$L/pack_list.txt"
  tar czf "$T" -T "$L/pack_list.txt"
}

if [ "${1:-}" = full ]; then
  [ -f "$L/FULL_JOBID.txt" ] && { echo "full already submitted: $(ids "$L/FULL_JOBID.txt")"; exit 1; }
  bash "$MOD/slurm/submit.sh" full; exit 0
fi

if [ ! -f "$L/REQUANT_JOBIDS.txt" ]; then
  echo "no requant submitted yet -> running requant_submit.sh"; bash "$MOD/requant/requant_submit.sh"
fi
RQ=$(ids "$L/REQUANT_JOBIDS.txt"); echo "== requant: ${RQ:-none}"; summ $RQ
if [ ! -f "$L/SMOKE_JOBID.txt" ]; then
  for j in $RQ; do
    if [ -z "$(unfinished "$j")" ] && sacct -X -n -j "$j" -o State | grep -qv COMPLETED; then
      echo "requant $j has non-COMPLETED tasks; fix first:"; sacct -X -j "$j" -o JobID%22,State,ExitCode,Elapsed; exit 3; fi
  done
  bash "$MOD/slurm/submit.sh" smoke "$(unfinished $RQ | paste -sd:)"; exit 0
fi
SJ=$(ids "$L/SMOKE_JOBID.txt"); echo "== smoke: $SJ"; summ $SJ
if [ -n "$(unfinished $SJ)" ]; then
  echo "smoke still running/pending; run again later"; squeue -u "$USER" -n rs17_smoke -o '%.20i %.9T %.10M %.25R' | head -12; exit 0; fi
if [ ! -f "$L/FULL_JOBID.txt" ]; then
  pack smoke; tail -5 "$L/smoke_report.txt"; echo; echo "send me the tar; after review: bash next.sh full"; exit 0
fi
FJ=$(ids "$L/FULL_JOBID.txt"); echo "== full: $FJ"; summ $FJ
if [ -n "$(unfinished $FJ)" ]; then echo "full still running/pending"; "$PY" tools/report.py full | tail -5; exit 0; fi
pack full; tail -5 "$L/full_report.txt"
