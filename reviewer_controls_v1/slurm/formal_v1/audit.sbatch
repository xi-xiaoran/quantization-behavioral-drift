#!/usr/bin/env bash
#SBATCH --job-name=rc_audit_formal
#SBATCH --partition=YOUR_PARTITION
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/root/workspace/reviewer_controls_v1/final_package/audit_%j.out
#SBATCH --error=/path/to/root/workspace/reviewer_controls_v1/final_package/audit_%j.err
set -euo pipefail
ROOT="/path/to/root"
RC="$ROOT/workspace/reviewer_controls_v1"
"$RC/formal_scripts/runtime_exec.sh" gptq "$RC/formal_src/audit_formal.py"
