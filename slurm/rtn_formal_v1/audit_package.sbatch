#!/usr/bin/env bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodelist=NODE_H200,NODE_A100,NODE_A100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=pfq_rtn_aud
#SBATCH --output=/path/to/root/workspace/logs/rtn_formal_v1/audit_%j.out
#SBATCH --error=/path/to/root/workspace/logs/rtn_formal_v1/audit_%j.err

set -euo pipefail

source /path/to/root/workspace/slurm/rtn_formal_v1/env.sh

PLAN="$RTNF/manifests/rtn_formal_submission_plan.json"

"$PY" "$RTNF/scripts/rtn_final_audit_package.py" \
    "$WS" \
    "$RTNF" \
    "$OUT" \
    "$PLAN"
