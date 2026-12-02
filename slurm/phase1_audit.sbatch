#!/bin/bash
#SBATCH -J pfq_cfv1p1aud
#SBATCH -p large
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /path/to/root/workspace/logs/%x_%j.out
#SBATCH -e /path/to/root/workspace/logs/%x_%j.err
set -euo pipefail
ROOT=/path/to/root
WS=${WS:-$ROOT/workspace}
ENVS=$ROOT/envs
module purge
module load YOUR_ANACONDA_MODULE
source "$ROOT/private/hf_env.sh"
cd "$WS"
"$ENVS/.conda_gptq/bin/python" "$WS/src/cfv1_audit.py" --workspace "$WS"
