#!/usr/bin/env bash
#SBATCH --job-name=rcC_coll_formal
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --nodelist=NODE_A100
#SBATCH --output=/path/to/root/workspace/reviewer_controls_v1/C_full_vocab/logs/formal_coll_%x_%A_%a.out
#SBATCH --error=/path/to/root/workspace/reviewer_controls_v1/C_full_vocab/logs/formal_coll_%x_%A_%a.err
set -euo pipefail
: "${RC_QZ:?RC_QZ required}"
ROOT="/path/to/root"
RC="$ROOT/workspace/reviewer_controls_v1"
MAP="$RC/shared/formal_maps/C_collection_${RC_QZ}.txt"
IDX="$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$MAP")"
test -n "$IDX"
"$RC/formal_scripts/runtime_exec.sh" "$RC_QZ" \
  "$RC/formal_src/c_collection.py" \
  --target-index "$IDX" --row-batch 4
