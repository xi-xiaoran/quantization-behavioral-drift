#!/usr/bin/env bash
set -euo pipefail
ROOT="/path/to/root"
PROJ="$ROOT/project"
WS="$PROJ/confirmatory_generalization_v1"

grep -q 'CONFIRMATORY_V1_STAGE0_AUDIT_PASS=true' "$WS/manifests/stage0_audit.log"
grep -q 'CONFIRMATORY_V1_STAGE1_AUDIT_PASS=true' "$WS/manifests/stage1_audit.log"

PRE="$(sbatch --parsable "$WS/slurm/stage2a_preflight.sbatch")"
ARR="$(sbatch --parsable --dependency="afterok:${PRE}" "$WS/slurm/stage2a_quantize_gptq_w4a16.sbatch")"
AUD="$(sbatch --parsable --dependency="afterok:${ARR}" "$WS/slurm/stage2a_audit.sbatch")"

echo "$PRE" > "$HOME/confirmatory_v1_stage2a_preflight_jobid.txt"
echo "$ARR" > "$HOME/confirmatory_v1_stage2a_quantize_jobid.txt"
echo "$AUD" > "$HOME/confirmatory_v1_stage2a_audit_jobid.txt"

echo "PRE=$PRE"
echo "ARR=$ARR"
echo "AUD=$AUD"
echo "CONFIRMATORY_V1_STAGE2A_SUBMITTED=true"
