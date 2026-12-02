#!/usr/bin/env bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodelist=NODE_H200,NODE_A100,NODE_A100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=pfq_rtn_reg
#SBATCH --output=/path/to/root/workspace/logs/rtn_formal_v1/registry_%j.out
#SBATCH --error=/path/to/root/workspace/logs/rtn_formal_v1/registry_%j.err

set -euo pipefail

source /path/to/root/workspace/slurm/rtn_formal_v1/env.sh

CONDREG="$RTNF/registry/rtn_formal_condition_registry_v1.json"
RUNTIME="$RTNF/runtime/rtn_w4_runtime_contract_v1.json"

"$PY" "$SRC/rtn_build_formal_registry.py" \
    --base-workspace "$WS" \
    --workspace "$RTNF" \
    --condition-registry "$CONDREG" \
    --runtime-contract "$RUNTIME"
