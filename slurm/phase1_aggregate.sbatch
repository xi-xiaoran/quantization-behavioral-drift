#!/bin/bash
#SBATCH -J pfq_cfv1p1agg
#SBATCH -p large
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH -t 08:00:00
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
"$ENVS/.conda_gptq/bin/python" "$WS/src/cfv1_aggregate.py" --workspace "$WS"
