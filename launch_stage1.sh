#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/root"
PROJ="$ROOT/project"
WS="$PROJ/confirmatory_generalization_v1"

grep -q \
  'CONFIRMATORY_V1_STAGE0_AUDIT_PASS=true' \
  "$WS/manifests/stage0_audit.log"

EV="$(sbatch --parsable "$WS/slurm/build_confirmatory_v1_evaluation_pools.sbatch")"
TOK="$(sbatch --parsable "$WS/slurm/build_confirmatory_v1_tokenized_calibration.sbatch")"

AUD="$(
  sbatch --parsable \
    --dependency="afterok:${EV}:${TOK}" \
    "$WS/slurm/audit_confirmatory_v1_stage1.sbatch"
)"

echo "$EV" > "$HOME/confirmatory_v1_stage1_eval_jobid.txt"
echo "$TOK" > "$HOME/confirmatory_v1_stage1_token_jobid.txt"
echo "$AUD" > "$HOME/confirmatory_v1_stage1_audit_jobid.txt"

echo "EV=$EV"
echo "TOK=$TOK"
echo "AUD=$AUD"
echo "CONFIRMATORY_V1_STAGE1_SUBMITTED=true"
