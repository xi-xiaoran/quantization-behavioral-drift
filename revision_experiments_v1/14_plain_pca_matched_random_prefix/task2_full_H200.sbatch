#!/bin/bash
#SBATCH --job-name=pca_r32rand
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/14_plain_pca_matched_random_prefix/formal_logs/full_%A_%a.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/14_plain_pca_matched_random_prefix/formal_logs/full_%A_%a.err

set -euo pipefail

ROOT=/path/to/root
WS=$ROOT/workspace
REV=$WS/revision_experiments_v1
CAN=$REV/11_plain_pca_complete_spectrum
NEW=$REV/14_plain_pca_matched_random_prefix

REG=$CAN/PLAIN_PCA_COMPLETE_CAUSAL_REGISTRY.tsv
WORKER=$NEW/source_snapshot/task2_matched_random_r32_FORMAL_20260921.py

OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"
RC="$WS/reviewer_controls_v1/formal_src"
OV="$WS/open_vocab_v1/mechanism_v1/src"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OPT:$RC:$OV:${PYTHONPATH:-}"

# 150 jobs:
#   task 0..49   -> seed 1701
#   task 50..99  -> seed 1702
#   task 100..149-> seed 1703

TID="$SLURM_ARRAY_TASK_ID"

if [ "$TID" -lt 0 ] || [ "$TID" -ge 150 ]; then
    echo "invalid array task id=$TID"
    exit 1
fi

CELL=$(( TID % 50 ))
SEED_INDEX=$(( TID / 50 ))

SEEDS=(1701 1702 1703)
SEED="${SEEDS[$SEED_INDEX]}"

# Header-aware registry lookup.
META=$(awk -F'\t' -v want="$CELL" '
NR==1 {
    for(i=1;i<=NF;i++) h[$i]=i
    next
}
$(h["array_id"])==want {
    printf "%s\t%s\t%s\t%s\t%s\n",
        $(h["quantizer"]),
        $(h["regime"]),
        $(h["condition_id"]),
        $(h["model_tag"]),
        $(h["layer"])
    exit
}
' "$REG")

if [ -z "$META" ]; then
    echo "registry lookup failed cell=$CELL"
    exit 1
fi

IFS=$'\t' read -r QZ REGIME CID MODEL LAYER <<< "$META"

if [ "$QZ" = "gptq" ]; then
    PY="$ROOT/envs/.conda_gptq/bin/python"
else
    PY="$ROOT/envs/.conda_awq/bin/python"
fi

DONE="$NEW/completion/cell_${CELL}_seed_${SEED}.done"

echo "============================================================"
echo "TASK2 FORMAL"
echo "============================================================"
echo "slurm_job=$SLURM_JOB_ID"
echo "slurm_array_job=$SLURM_ARRAY_JOB_ID"
echo "slurm_array_task=$TID"
echo "cell=$CELL"
echo "seed=$SEED"
echo "regime=$REGIME"
echo "quantizer=$QZ"
echo "condition=$CID"
echo "model=$MODEL"
echo "layer=$LAYER"
echo "python=$PY"
echo "worker=$WORKER"
echo "worker_sha256=$(sha256sum "$WORKER" | awk '{print $1}')"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "start=$(date -Is)"
echo "============================================================"

# Safe resume for later retries.
# Only our own post-success sentinel is authoritative.
if [ -f "$DONE" ]; then
    echo "TASK2_ALREADY_COMPLETED=true cell=$CELL seed=$SEED"
    exit 0
fi

"$PY" "$WORKER" \
    --array-id "$CELL" \
    --random-seed "$SEED"

mkdir -p "$NEW/completion"

cat > "$DONE.tmp" <<EOF
array_task_id=$TID
cell=$CELL
seed=$SEED
regime=$REGIME
quantizer=$QZ
condition_id=$CID
model_tag=$MODEL
layer=$LAYER
slurm_job_id=$SLURM_JOB_ID
worker_sha256=$(sha256sum "$WORKER" | awk '{print $1}')
completed_at=$(date -Is)
EOF

mv "$DONE.tmp" "$DONE"

echo "TASK2_FORMAL_CELL_PASS=true cell=$CELL seed=$SEED"
echo "end=$(date -Is)"
