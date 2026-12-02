#!/usr/bin/env bash
#SBATCH --job-name=rc_summary_formal
#SBATCH --partition=YOUR_PARTITION
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/root/workspace/reviewer_controls_v1/final_package/summary_%j.out
#SBATCH --error=/path/to/root/workspace/reviewer_controls_v1/final_package/summary_%j.err
set -euo pipefail
ROOT="/path/to/root"
RC="$ROOT/workspace/reviewer_controls_v1"
"$RC/formal_scripts/runtime_exec.sh" gptq "$RC/formal_src/summarize_observed.py"
