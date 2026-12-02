#!/usr/bin/env bash
set -euo pipefail

source /path/to/root/workspace/slurm/awq_formal_v1/env.sh

"$PY" - "$WS" "$AWF" "$OUT" <<'PY'
import hashlib
import json
import shutil
import tarfile
import time
from pathlib import Path
import sys

ws = Path(sys.argv[1]).resolve()
awf = Path(sys.argv[2]).resolve()
out = Path(sys.argv[3]).resolve()

regp = awf/"registry"/"phase1_mechanism_pipeline_registry_v1.json"
runtimep = awf/"runtime"/"awq_w4_runtime_contract_v1.json"

def load(p):
    with open(p,"r",encoding="utf-8") as f:
        return json.load(f)

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    return h.hexdigest()

reg=load(regp)

assert reg["status"] == "FROZEN"
assert reg["technical_smoke"] is False
assert reg["scientific_output"] is True
assert reg["legacy_discovery_result_reuse"] is False

assert reg["counts"] == {
    "models":5,
    "tasks":5,
    "conditions":10,
    "collection_targets":15,
    "basis_targets":15,
    "causal_targets":30,
}

###############################################################################
# CONDITION CHECKPOINT AUDIT
###############################################################################

condition_records=[]

for c in reg["conditions"]:
    mp=Path(c["condition_manifest"])
    cp=Path(c["checkpoint_dir"])

    assert mp.is_file(), mp
    assert (cp/"config.json").is_file(), cp
    assert sha(mp) == c["condition_manifest_sha256"]

    m=load(mp)

    assert m["status"] == "PASS"
    assert m["condition_id"] == c["condition_id"]
    assert str(m["quantizer"]).lower() == "awq"
    assert m["reused_quantized_checkpoint"] is False
    assert m["legacy_result_reuse"] is False
    assert m["decode_reencode_used"] is False
    assert m["calibration_input_mode"] == "direct_token_ids"
    assert int(m["calibration_sequences"]) == 128
    assert int(m["calibration_sequence_length_tokens"]) == 2048
    assert int(m["exact_calibration_token_budget"]) == 262144

    condition_records.append({
        "condition_id":c["condition_id"],
        "manifest":str(mp),
        "manifest_sha256":sha(mp),
    })

assert len(condition_records) == 10

###############################################################################
# SCIENTIFIC ARTIFACT AUDIT
###############################################################################

artifact_records=[]

def check_manifest(p, target, kind):
    assert p.is_file(), p
    m=load(p)

    assert m["status"] == "PASS", p
    assert m.get("technical_smoke") is False, p
    assert m["semantic_hash"] == target["semantic_hash"], p

    # target_id is present in normal CFV1 manifests.
    if "target_id" in m:
        assert m["target_id"] == target["target_id"], p

    artifact_records.append({
        "type":kind,
        "id":target["target_id"],
        "manifest":str(p),
        "manifest_sha256":sha(p),
        "semantic_hash":target["semantic_hash"],
    })

for t in reg["collection_targets"]:
    check_manifest(
        out/"collection"/t["target_id"]/"manifest.json",
        t,
        "collection",
    )

for t in reg["basis_targets"]:
    check_manifest(
        out/"basis"/t["target_id"]/"manifest.json",
        t,
        "basis",
    )

for t in reg["causal_targets"]:
    check_manifest(
        out/"causal"/t["condition_id"]/
        f"layer_{t['layer']}"/"manifest.json",
        t,
        "causal",
    )

assert len([x for x in artifact_records if x["type"]=="collection"]) == 15
assert len([x for x in artifact_records if x["type"]=="basis"]) == 15
assert len([x for x in artifact_records if x["type"]=="causal"]) == 30

# Exact physical counts: catches stray/mixed artifacts.
physical_collection=list((out/"collection").glob("*/manifest.json"))
physical_basis=list((out/"basis").glob("*/manifest.json"))
physical_causal=list((out/"causal").glob("*/layer_*/manifest.json"))

assert len(physical_collection) == 15, len(physical_collection)
assert len(physical_basis) == 15, len(physical_basis)
assert len(physical_causal) == 30, len(physical_causal)

###############################################################################
# SUMMARY AUDIT
###############################################################################

required_summary=[
    "condition_layer_metrics.csv",
    "e1_behavior.csv",
    "e2_geometry.json",
    "e5_rank_bootstrap.json",
    "e6_necessity.json",
    "phase1_summary.json",
    "task_layer_metrics.csv",
]

summary_hashes={}

for name in required_summary:
    p=out/"summary"/name
    assert p.is_file(), p
    assert p.stat().st_size > 0, p
    summary_hashes[name]=sha(p)

###############################################################################
# FINAL VERDICT
###############################################################################

final_audit={
    "status":"PASS",
    "scientific_verdict":
        "AWQ_W4_FIVE_MODEL_FIVE_TASK_TWO_CALIBRATION_E1_E6_PIPELINE_FROZEN",

    "quantizer":"AWQ",
    "weight_bits":4,
    "activation_bits":16,
    "group_size":128,

    "n_models":5,
    "n_tasks":5,
    "n_conditions":10,

    "n_collection_artifacts":15,
    "n_basis_artifacts":15,
    "n_causal_condition_layers":30,

    "technical_smoke":False,
    "legacy_discovery_result_reuse":False,

    "registry":str(regp),
    "registry_sha256":sha(regp),

    "runtime_contract":str(runtimep),
    "runtime_contract_sha256":sha(runtimep),

    "conditions":condition_records,
    "artifacts":artifact_records,
    "summary_sha256":summary_hashes,
}

auditp=out/"AWQ_FINAL_AUDIT.json"
auditp.write_text(
    json.dumps(final_audit,indent=2,sort_keys=True)+"\n"
)

###############################################################################
# SCIENTIFIC PACKAGE
###############################################################################

stamp=time.strftime("%Y%m%d_%H%M%S")
stage=awf/"manifests"/f"package_stage_{stamp}"
stage.mkdir(parents=True,exist_ok=False)

shutil.copytree(out/"summary",stage/"summary")
shutil.copy2(auditp,stage/"AWQ_FINAL_AUDIT.json")

am=stage/"artifact_manifests"

for rec in artifact_records:
    src=Path(rec["manifest"])
    dst=am/src.relative_to(out)
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)

prov=stage/"provenance"
prov.mkdir()

for p in [
    awf/"registry"/"phase_awq_w4_formal_condition_registry_v1.json",
    regp,
    runtimep,
    awf/"runtime"/"awq_worker_sha256.txt",
    awf/"manifests"/"awq_formal_registry_preflight.json",
    awf/"manifests"/"awq_formal_submission_plan.json",
]:
    assert p.is_file(), p
    shutil.copy2(p,prov/p.name)

cm=prov/"condition_manifests"
cm.mkdir()

for c in reg["conditions"]:
    p=Path(c["condition_manifest"])
    shutil.copy2(
        p,
        cm/f"{c['model_tag']}__{c['calibration_source']}.json"
    )

assert len(list(cm.glob("*.json"))) == 10

package=ws/f"phase1_awq_w4_scientific_results_{stamp}.tar.gz"

with tarfile.open(package,"w:gz") as tar:
    tar.add(
        stage,
        arcname="phase1_awq_w4_scientific_results",
    )

package_sha=sha(package)

latest={
    "status":"PASS",
    "package":str(package),
    "sha256":package_sha,
    "final_audit":str(auditp),
    "final_audit_sha256":sha(auditp),
}

latestp=awf/"manifests"/"AWQ_PACKAGE_LATEST.json"
latestp.write_text(
    json.dumps(latest,indent=2,sort_keys=True)+"\n"
)

print("AWQ_FORMAL_FINAL_AUDIT_PASS=true")
print("conditions=10 collection=15 basis=15 causal=30")
print("AWQ_SCIENTIFIC_PACKAGE=",package)
print("AWQ_SCIENTIFIC_PACKAGE_SHA256=",package_sha)
PY
