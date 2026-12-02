#!/usr/bin/env bash
#SBATCH --job-name=rcB_causal_formal
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --nodelist=NODE_A100
#SBATCH --output=/path/to/root/workspace/reviewer_controls_v1/B_basis_sensitivity/logs/formal_causal_%x_%A_%a.out
#SBATCH --error=/path/to/root/workspace/reviewer_controls_v1/B_basis_sensitivity/logs/formal_causal_%x_%A_%a.err

set -euo pipefail

ROOT="/path/to/root"
RC="$ROOT/workspace/reviewer_controls_v1"

T="${SLURM_ARRAY_TASK_ID}"

# One authoritative 75-cell array:
#
#   0--29  : GPTQ
#   30--59 : AWQ
#   60--74 : RTN
#
# Each quantizer-specific map stores the global condition-layer
# cell indices expected by b_causal.py.

if (( T >= 0 && T < 30 )); then
    RC_QZ="gptq"
    LOCAL="$T"

elif (( T >= 30 && T < 60 )); then
    RC_QZ="awq"
    LOCAL="$((T - 30))"

elif (( T >= 60 && T < 75 )); then
    RC_QZ="rtn"
    LOCAL="$((T - 60))"

else
    echo "Invalid B array task: $T" >&2
    exit 2
fi

MAP="$RC/shared/formal_maps/cells_${RC_QZ}.txt"

IDX="$(
    sed -n "$((LOCAL + 1))p" "$MAP"
)"

test -n "$IDX"

echo "B_ARRAY_TASK=$T"
echo "B_QUANTIZER=$RC_QZ"
echo "B_LOCAL_INDEX=$LOCAL"
echo "B_GLOBAL_CELL_INDEX=$IDX"

"$RC/formal_scripts/runtime_exec.sh" \
    "$RC_QZ" \
    "$RC/formal_src/b_causal.py" \
    --cell-index "$IDX" \
    --row-batch 2 \
    --method-batch 12
