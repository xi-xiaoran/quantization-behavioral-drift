#!/bin/bash
#SBATCH --job-name=rs18
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=110G
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/18_decision_aware_bases/logs/rs18_%x_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/18_decision_aware_bases/logs/rs18_%x_%A_%a.err
# Submit through slurm/submit.sh (A100_80/H200-only node filter, walltime, array, job-ID capture).
set -euo pipefail
STAGE="${1:?stage required: smoke|full}"
JOB="$SLURM_ARRAY_TASK_ID"
ROOT="/path/to/root"
WS="$ROOT/workspace"
MOD="$WS/revision_experiments_v1/18_decision_aware_bases"
ENVS="$ROOT/envs"
PERT=$(awk -F'\t' -v j="$JOB" 'NR>1 && $2==j {print $7; exit}' "$MOD/protocol/RS18_CELL_REGISTRY_v1.tsv")
case "$PERT" in
  gptq) PY="$ENVS/.conda_gptq/bin/python" ;;
  awq|rtn|noise) PY="$ENVS/.conda_awq/bin/python"
     export TORCH_EXTENSIONS_DIR="$ROOT/.cache/torch_extensions_awq" ;;
  *) echo "unknown perturbation for job $JOB: '$PERT'"; exit 2 ;;
esac
module purge
module load YOUR_ANACONDA_MODULE
module load YOUR_CUDA_MODULE
export HF_HOME="$ROOT/hf" HF_DATASETS_CACHE="$ROOT/hf/datasets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TMPDIR="$ROOT/tmp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1:$WS/reviewer_controls_v1/formal_src:$WS/open_vocab_v1/mechanism_v1/src:$WS/src:${PYTHONPATH:-}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
echo "slurm=$SLURM_JOB_ID job=$JOB perturbation=$PERT stage=$STAGE node=$(hostname)"
"$PY" "$MOD/src/rs18_worker.py" --job "$JOB" --stage "$STAGE"
echo "RS18_JOB_PASS=true job=$JOB stage=$STAGE"
