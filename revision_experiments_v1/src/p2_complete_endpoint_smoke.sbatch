#!/bin/bash
#SBATCH --job-name=p2ep_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodelist=NODE_H200
#SBATCH --output=/path/to/root/workspace/revision_experiments_v1/logs/p2_endpoint_smoke_%j.out
#SBATCH --error=/path/to/root/workspace/revision_experiments_v1/logs/p2_endpoint_smoke_%j.err

set -euo pipefail

ROOT="/path/to/root"
WS="$ROOT/workspace"
OV="$WS/open_vocab_v1"
NEW="$WS/revision_experiments_v1"
P2="$WS/p2_candidate_interface_v1"
MOD="$NEW/09_p2_complete_endpoint"

AWQPY="$ROOT/envs/.conda_awq/bin/python"
OPT="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1"

export HF_HOME="$ROOT/hf"
export HF_DATASETS_CACHE="$ROOT/hf/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OPT:$OV/mechanism_v1/src:${PYTHONPATH:-}"

mkdir -p "$NEW/logs" "$MOD/forward/smoke" "$MOD/reverse/smoke"

echo "============================================================"
echo "P2 COMPLETE ENDPOINT SMOKE"
echo "============================================================"
echo "job=$SLURM_JOB_ID"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"
echo "python=$AWQPY"

# Resolve the smoke condition from the frozen registry instead of
# hard-coding a positional P2 index.
SMOKE_IDX=$(
python3 - <<'PY'
import json
from pathlib import Path

p=Path(
    "/path/to/root/projects/"
    "workspace/"
    "p2_candidate_interface_v1/registry/P2_FORMAL_REGISTRY_v1.json"
)
x=json.load(open(p))

hits=[]
for i,c in enumerate(x["cells"]):
    if (
        c["quantizer"]=="awq"
        and c["model_tag"]=="qwen25_7b_instruct"
        and "calib-c4" in c["condition_id"]
    ):
        hits.append((i,c["condition_id"]))

if len(hits)!=1:
    raise SystemExit(f"expected exactly one smoke cell, got {hits}")

print(hits[0][0])
PY
)

echo "smoke_index=$SMOKE_IDX"

python3 - <<PY
import json
p="$P2/registry/P2_FORMAL_REGISTRY_v1.json"
x=json.load(open(p))
c=x["cells"][int("$SMOKE_IDX")]
print("smoke_condition=",c["condition_id"])
print("smoke_model=",c["model_tag"])
print("smoke_quantizer=",c["quantizer"])
print("smoke_layer=",c["layer"])
PY

"$AWQPY" - <<'PY'
import awq, torch, transformers, sys
print("AWQ_IMPORT_PRECHECK=true")
print("python=",sys.executable)
print("torch=",torch.__version__)
print("transformers=",transformers.__version__)
PY

echo
echo "================ FORWARD ================"

"$AWQPY" "$NEW/src/p2_complete_endpoint_forward.py" \
  --p2-cell-index "$SMOKE_IDX" \
  --row-batch 8 \
  --method-batch 1 \
  --output-root "$MOD/forward/smoke"

echo
echo "================ REVERSE ================"

"$AWQPY" "$NEW/src/p2_complete_endpoint_reverse.py" \
  --p2-cell-index "$SMOKE_IDX" \
  --row-batch 8 \
  --method-batch 1 \
  --output-root "$MOD/reverse/smoke"

echo
echo "================ VALIDATE ================"

python3 - <<PY
import json
from pathlib import Path

P2=Path("$P2")
MOD=Path("$MOD")

reg=json.load(open(P2/"registry/P2_FORMAL_REGISTRY_v1.json"))
c=reg["cells"][int("$SMOKE_IDX")]

qz=c["quantizer"]
cid=c["condition_id"]
layer=int(c["layer"])

paths={
    "forward":
        MOD/"forward/smoke"/qz/cid/f"layer_{layer}"/"manifest.json",
    "reverse":
        MOD/"reverse/smoke"/qz/cid/f"layer_{layer}"/"manifest.json",
}

for direction,p in paths.items():
    if not p.is_file():
        raise RuntimeError(f"{direction}: missing manifest {p}")

    m=json.load(open(p))

    if m.get("status")!="PASS":
        raise RuntimeError(
            f"{direction}: status={m.get('status')} "
            f"error={m.get('error')}"
        )

    if m.get("methods")!=["zero","endpoint"]:
        raise RuntimeError(
            f"{direction}: bad methods {m.get('methods')}"
        )

    if m.get("candidate_sizes")!=[2,4,16,128,"full"]:
        raise RuntimeError(
            f"{direction}: bad candidate sizes"
        )

    if m.get("endpoint_policy")!="fold_local_full_uncapped_basis":
        raise RuntimeError(
            f"{direction}: bad endpoint policy"
        )

    if (
        int(m["total_transformer_forwards"])
        != int(m["expected_transformer_forwards"])
    ):
        raise RuntimeError(
            f"{direction}: forward count mismatch "
            f"{m['total_transformer_forwards']} vs "
            f"{m['expected_transformer_forwards']}"
        )

    print(
        direction,
        "PASS",
        "forwards=",
        m["total_transformer_forwards"],
    )

print("P2_COMPLETE_ENDPOINT_SMOKE_PASS=true")
PY

echo "P2_COMPLETE_ENDPOINT_SMOKE_JOB_PASS=true"
