#!/bin/bash
#SBATCH --job-name=p5pk_adm
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/p5_packed_admission_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/p5_packed_admission_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
NEW="$WS/revision_experiments_v1"
P5="$NEW/01_p5_alt_folds"

PY="$ROOT/envs/.conda_gptq/bin/python"
REG="$P5/packed_execution/P5_PACKED_ADMISSION_REGISTRY.tsv"

read -r PACK MEMBER < <(
  "$PY" - "$REG" "$SLURM_ARRAY_TASK_ID" <<'PY'
import csv,sys

reg=sys.argv[1]
aid=int(sys.argv[2])

with open(reg,newline="") as f:
    rows=list(csv.DictReader(f,delimiter="\t"))

h=[r for r in rows if int(r["admission_id"])==aid]

assert len(h)==1

print(h[0]["pack_id"],h[0]["member_array_id"])
PY
)

echo "admission_array_id=$SLURM_ARRAY_TASK_ID"
echo "pack=$PACK"
echo "member=$MEMBER"
echo "host=$(hostname)"
echo "start=$(date -Is)"

"$PY" "$NEW/src/p5_packed_driver.py" \
  --pack-id "$PACK" \
  --only-member-id "$MEMBER"

echo "end=$(date -Is)"
echo "P5_PACKED_ADMISSION_SBATCH_PASS=true"
