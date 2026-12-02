#!/usr/bin/env bash
#SBATCH -J pfq_cfv1s2aud
#SBATCH -p large
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o /path/to/root/workspace/logs/%x_%j.out
#SBATCH -e /path/to/root/workspace/logs/%x_%j.err
set -euo pipefail
ROOT="/path/to/root"
PROJ="$ROOT/project"
WS="$PROJ/confirmatory_generalization_v1"
module purge
module load YOUR_ANACONDA_MODULE
python "$WS/src/audit_confirmatory_v1_stage2a.py" --workspace "$WS" | tee "$WS/manifests/stage2a_audit.log"
