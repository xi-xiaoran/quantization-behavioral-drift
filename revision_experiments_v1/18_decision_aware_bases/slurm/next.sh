#!/bin/bash
# One command for every step; job IDs are read from logs/*_JOBID.txt.
#   bash next.sh        -> submit smoke, then show status, then pack the smoke report
#   bash next.sh full   -> submit the full run (after the smoke report was reviewed)
set -euo pipefail
ROOT=/path/to/root
MOD=$ROOT/workspace/revision_experiments_v1/18_decision_aware_bases
PY=$ROOT/envs/.conda_gptq/bin/python
L=$MOD/logs; mkdir -p "$L"; cd "$MOD"
unfinished() { for j in "$@"; do [ -n "$(squeue -h -j "$j" -o %i 2>/dev/null)" ] && echo "$j"; done; true; }
summ() { for j in "$@"; do echo "-- $j"; sacct -X -n -j "$j" -o State%14 | sort | uniq -c; done; }
ids() { [ -f "$1" ] && awk '{print $NF}' "$1" | paste -sd' ' || true; }
pack() {
  local S=$1 T="$MOD/rs18_${1}_$(date +%m%d_%H%M).tar.gz"
  "$PY" "$MOD/tools/report.py" "$S" > /dev/null
  if [ "$S" = full ]; then find "$S" \( -name summary.json -o -name causal.pt \) > "$L/pack_list.txt"
  else find "$S" -name summary.json > "$L/pack_list.txt"; fi
  grep -l -E "Traceback|cell_failed|CANCELLED|DUE TO TIME" "$L"/rs18_rs18_"$S"_*.err "$L"/rs18_rs18_"$S"_*.out 2>/dev/null >> "$L/pack_list.txt" || true
  echo "logs/${S}_report.txt" >> "$L/pack_list.txt"
  sed -i "s#^$MOD/##" "$L/pack_list.txt"
  tar czf "$T" -T "$L/pack_list.txt"
}
if [ "${1:-}" = full ]; then
  [ -f "$L/FULL_JOBID.txt" ] && { echo "full already submitted: $(ids "$L/FULL_JOBID.txt")"; exit 1; }
  bash "$MOD/slurm/submit.sh" full; exit 0
fi
if [ ! -f "$L/SMOKE_JOBID.txt" ]; then bash "$MOD/slurm/submit.sh" smoke; exit 0; fi
SJ=$(ids "$L/SMOKE_JOBID.txt"); echo "== smoke: $SJ"; summ $SJ
if [ -n "$(unfinished $SJ)" ]; then echo "smoke still running/pending; run again later"; squeue -u "$USER" -n rs18_smoke -o '%.20i %.9T %.10M %.25R' | head -12; exit 0; fi
if [ ! -f "$L/FULL_JOBID.txt" ]; then pack smoke; tail -5 "$L/smoke_report.txt"; echo; echo "send me the tar; after review: bash slurm/next.sh full"; exit 0; fi
FJ=$(ids "$L/FULL_JOBID.txt"); echo "== full: $FJ"; summ $FJ
if [ -n "$(unfinished $FJ)" ]; then echo "full still running/pending"; "$PY" tools/report.py full | tail -4 | grep -v "^missing"; exit 0; fi
pack full; tail -5 "$L/full_report.txt" | grep -v "^missing"
