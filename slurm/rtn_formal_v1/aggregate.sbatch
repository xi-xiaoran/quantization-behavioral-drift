#!/usr/bin/env bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodelist=NODE_H200,NODE_A100,NODE_A100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=pfq_rtn_agg
#SBATCH --output=/path/to/root/workspace/logs/rtn_formal_v1/aggregate_%j.out
#SBATCH --error=/path/to/root/workspace/logs/rtn_formal_v1/aggregate_%j.err

set -euo pipefail

source /path/to/root/workspace/slurm/rtn_formal_v1/env.sh

"$PY" "$SRC/cfv1_aggregate.py" \
    --workspace "$RTNF" \
    --input-root "$OUT" \
    --output-root "$OUT"
