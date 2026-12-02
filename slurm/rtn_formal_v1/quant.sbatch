#!/usr/bin/env bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodelist=NODE_H200,NODE_A100,NODE_A100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=01:30:00
#SBATCH --job-name=pfq_rtnQ
#SBATCH --output=/path/to/root/workspace/logs/rtn_formal_v1/quant_%A_%a.out
#SBATCH --error=/path/to/root/workspace/logs/rtn_formal_v1/quant_%A_%a.err
#SBATCH --array=0-4%3

set -euo pipefail

source /path/to/root/workspace/slurm/rtn_formal_v1/env.sh

CONDREG="$RTNF/registry/rtn_formal_condition_registry_v1.json"

"$PY" "$SRC/fresh_quantize_rtn_w4a16.py" \
    --condition-registry "$CONDREG" \
    --condition-index "$SLURM_ARRAY_TASK_ID"
