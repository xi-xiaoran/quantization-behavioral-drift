#!/usr/bin/env bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodelist=NODE_H200
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=140G
#SBATCH --time=04:00:00
#SBATCH --job-name=pfq_rtn_smoke2
#SBATCH --output=/path/to/root/workspace/logs/rtn_smoke_v1/rtn_smoke_resume_%j.out
#SBATCH --error=/path/to/root/workspace/logs/rtn_smoke_v1/rtn_smoke_resume_%j.err

set -euo pipefail

source /path/to/root/workspace/slurm/rtn_smoke_v1/env.sh

CONDREG="$RTNSM/registry/rtn_smoke_condition_registry_v1.json"
RUNTIME="$RTNSM/runtime/rtn_w4_runtime_contract_v1.json"

OUT="$RTNSM/outputs/phase1_mechanism_smoke_v1/job_${SLURM_JOB_ID}"

mkdir -p "$OUT"

echo "============================================================"
echo "RTN FULLCHAIN SMOKE"
echo "============================================================"
echo "job=$SLURM_JOB_ID"
echo "host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

###############################################################################
# 1. Fresh Qwen2.5-7B RTN W4A16/G128 checkpoint
###############################################################################

"$PY" - "$CONDREG" <<'PYQ'
import json
import sys
from pathlib import Path

reg=json.load(open(sys.argv[1]))
assert len(reg["conditions"])==1

c=reg["conditions"][0]

mp=Path(c["condition_manifest"])
cp=Path(c["checkpoint_dir"])

if not mp.is_file():
    raise RuntimeError(f"missing existing RTN smoke manifest: {mp}")

if not cp.is_dir():
    raise RuntimeError(f"missing existing RTN smoke checkpoint: {cp}")

m=json.load(open(mp))

checks={
    "status": m.get("status")=="PASS",
    "completed": m.get("completed") is True,
    "condition_id": m.get("condition_id")==c["condition_id"],
    "quantizer": str(m.get("quantizer","")).lower()=="rtn",
    "weight_bits": int(m.get("weight_bits",-1))==4,
    "activation_bits": int(m.get("activation_bits",-1))==16,
    "group_size": int(m.get("group_size",-1))==128,
    "calibration_used": m.get("calibration_used") is False,
    "legacy_result_reuse": m.get("legacy_result_reuse") is False,
    "technical_smoke": m.get("technical_smoke") is True,
    "scientific_output": m.get("scientific_output") is False,
    "reload_finite":
        m.get("reload_probe",{}).get("finite") is True,
}

bad=[k for k,v in checks.items() if not v]

if bad:
    raise RuntimeError(
        "existing RTN smoke checkpoint failed reuse audit: "
        + ",".join(bad)
    )

print("RTN_W4_QUANTIZATION_REUSE_SMOKE_PASS=true")
print("condition_id="+c["condition_id"])
print("checkpoint="+str(cp))
PYQ

echo "RTN_W4_QUANTIZATION_SMOKE_PASS=true"

###############################################################################
# 2. Build one-condition RTN pipeline registry
###############################################################################

"$PY" "$RTNSRC/rtn_build_pipeline_registry.py" \
    --base-workspace "$WS" \
    --workspace "$RTNSM" \
    --condition-registry "$CONDREG" \
    --runtime-contract "$RUNTIME" \
    --technical-smoke

REG="$RTNSM/registry/phase1_mechanism_pipeline_registry_v1.json"

###############################################################################
# 3. Strict registry sanity
###############################################################################

"$PY" - "$REG" <<'PY'
import json,sys

x=json.load(open(sys.argv[1]))

assert x["status"]=="FROZEN"
assert x["technical_smoke"] is True
assert x["scientific_output"] is False
assert x["legacy_discovery_result_reuse"] is False

assert x["counts"]["models"] == 1
assert x["counts"]["conditions"] == 1
assert x["counts"]["collection_targets"] == 2
assert x["counts"]["basis_targets"] == 2
assert x["counts"]["causal_targets"] == 3

c=x["conditions"][0]

assert c["quantizer"].lower()=="rtn"
assert c["calibration_used"] is False
assert c["calibration_source"]=="na"

print("RTN_SMOKE_REGISTRY_AUDIT_PASS=true")
print("condition_id="+c["condition_id"])
PY

###############################################################################
# 4. Resolve target IDs
###############################################################################

read MODEL CID < <(
"$PY" - "$REG" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
c=x["conditions"][0]
print(c["model_tag"], c["condition_id"])
PY
)

FP="fp__${MODEL}"
Q="q__${CID}"

echo "FP_TARGET=$FP"
echo "Q_TARGET=$Q"

###############################################################################
# 5. Collections: FP + RTN
###############################################################################

for TID in "$FP" "$Q"; do
    echo "COLLECT target=$TID"

    "$PY" "$RTNSRC/cfv1_collect.py" \
        --workspace "$RTNSM" \
        --target-id "$TID" \
        --smoke-rows-per-task 25 \
        --batch-size 8 \
        --output-root "$OUT"
done

echo "RTN_SMOKE_COLLECTIONS_PASS=true"

###############################################################################
# 6. Task-shared bases: FP + RTN
###############################################################################

for TID in "$FP" "$Q"; do
    echo "BASIS target=$TID"

    "$PY" "$RTNSRC/cfv1_fit_basis.py" \
        --workspace "$RTNSM" \
        --target-id "$TID" \
        --input-root "$OUT" \
        --output-root "$OUT" \
        --technical-smoke
done

echo "RTN_SMOKE_BASES_PASS=true"

###############################################################################
# 7. Three frozen causal depths
###############################################################################

"$PY" - "$REG" "$OUT/causal_targets.txt" <<'PY'
import json,sys

reg=json.load(open(sys.argv[1]))
targets=reg["causal_targets"]

assert len(targets)==3

with open(sys.argv[2],"w") as f:
    for t in targets:
        f.write(t["target_id"]+"\n")

print("RTN_SMOKE_CAUSAL_TARGET_MAP_PASS=true")
PY

while IFS= read -r TID; do
    echo "CAUSAL target=$TID"

    "$PY" "$RTNSRC/cfv1_causal.py" \
        --workspace "$RTNSM" \
        --target-id "$TID" \
        --input-root "$OUT" \
        --output-root "$OUT" \
        --technical-smoke \
        --smoke-ranks "1,2,4,8" \
        --row-batch 2 \
        --method-batch 8

done < "$OUT/causal_targets.txt"

echo "RTN_SMOKE_CAUSAL_E3_E6_PASS=true"

###############################################################################
# 8. Aggregate
###############################################################################

"$PY" "$RTNSRC/cfv1_aggregate.py" \
    --workspace "$RTNSM" \
    --input-root "$OUT" \
    --output-root "$OUT" \
    --technical-smoke

echo "RTN_SMOKE_AGGREGATE_PASS=true"

###############################################################################
# 9. Existing pipeline audit
###############################################################################

"$PY" "$RTNSRC/cfv1_audit.py" \
    --workspace "$RTNSM" \
    --input-root "$OUT" \
    --technical-smoke

echo "RTN_SMOKE_PIPELINE_AUDIT_PASS=true"

###############################################################################
# 10. Required summary products
###############################################################################

"$PY" - "$OUT" <<'PY'
import sys
from pathlib import Path

root=Path(sys.argv[1])
summary=root/"summary"

required=[
    "condition_layer_metrics.csv",
    "e1_behavior.csv",
    "e2_geometry.json",
    "e5_rank_bootstrap.json",
    "e6_necessity.json",
    "phase1_summary.json",
    "task_layer_metrics.csv",
]

for name in required:
    p=summary/name
    if not p.is_file():
        raise RuntimeError(f"missing summary: {p}")
    if p.stat().st_size <= 0:
        raise RuntimeError(f"empty summary: {p}")

print("RTN_SMOKE_SUMMARY_FILES_PASS=true")
PY

echo
echo "============================================================"
echo "RTN E1-E6 FULLCHAIN SMOKE PASS"
echo "============================================================"

echo "RTN_E1_E6_FULLCHAIN_SMOKE_PASS=true"
echo "technical_smoke=true"
echo "scientific_output=false"
echo "smoke_root=$OUT"
