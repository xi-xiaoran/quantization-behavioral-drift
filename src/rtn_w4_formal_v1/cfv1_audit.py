#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from cfv1_pipeline_common import atomic_json, load_json, sha256_file


def source_sha(): return sha256_file(Path(__file__).resolve())


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--workspace",required=True); ap.add_argument("--input-root"); ap.add_argument("--technical-smoke",action="store_true"); args=ap.parse_args(); ws=Path(args.workspace).resolve(); reg=load_json(ws/"registry"/"phase1_mechanism_pipeline_registry_v1.json"); root=Path(args.input_root).resolve() if args.input_root else ws/"outputs"/"phase1_mechanism_v1"
    artifacts=[]
    active_cid = reg["conditions"][0]["condition_id"] if args.technical_smoke else None
    active_model = reg["conditions"][0]["model_tag"] if args.technical_smoke else None
    collection_targets = [t for t in reg["collection_targets"] if t["target_id"] in (f"fp__{active_model}", f"q__{active_cid}")] if args.technical_smoke else reg["collection_targets"]
    basis_targets = [t for t in reg["basis_targets"] if t["target_id"] in (f"fp__{active_model}", f"q__{active_cid}")] if args.technical_smoke else reg["basis_targets"]
    # Collection.
    for t in collection_targets:
        p=root/"collection"/t["target_id"]/"manifest.json"; m=load_json(p)
        if m["status"]!="PASS" or m["semantic_hash"]!=t["semantic_hash"] or bool(m["technical_smoke"])!=bool(args.technical_smoke): raise RuntimeError(f"collection audit failed {t['target_id']}")
        expected_rows = {x["task"]: int(x["n_rows"]) for x in reg["tasks"]}
        for task,rec in m["tasks"].items():
            if not args.technical_smoke and int(rec["rows"]) != expected_rows[task]:
                raise RuntimeError(f"collection row-count mismatch {t['target_id']} {task}: {rec['rows']} != {expected_rows[task]}")
            for key in ("hidden_path","behavior_path"):
                q=Path(rec[key]);
                if not q.is_file(): raise FileNotFoundError(q)
        artifacts.append({"type":"collection","id":t["target_id"],"manifest":str(p),"manifest_sha256":sha256_file(p)})
    for t in basis_targets:
        p=root/"basis"/t["target_id"]/"manifest.json"; m=load_json(p)
        if m["status"]!="PASS" or m["semantic_hash"]!=t["semantic_hash"] or bool(m["technical_smoke"])!=bool(args.technical_smoke): raise RuntimeError(f"basis audit failed {t['target_id']}")
        if int(m["m_shared"])!=5 or int(m["max_shared_dim"])!=48 or m["no_padding"] is not True: raise RuntimeError("basis protocol drift")
        for _layer, folds in m["shared_rank_by_layer_fold"].items():
            if len(folds) != 5 or any(int(k) < 0 or int(k) > 48 for k in folds.values()):
                raise RuntimeError(f"basis rank audit failed {t['target_id']} {_layer}: {folds}")
        artifacts.append({"type":"basis","id":t["target_id"],"manifest":str(p),"manifest_sha256":sha256_file(p)})
    # Smoke only runs one condition's three layers; full requires all 30.
    causal_targets=reg["causal_targets"]
    if args.technical_smoke:
        causal_targets=[t for t in causal_targets if t["condition_id"]==reg["conditions"][0]["condition_id"]]
    for t in causal_targets:
        p=root/"causal"/t["condition_id"]/f"layer_{t['layer']}"/"manifest.json"; m=load_json(p)
        if m["status"]!="PASS" or bool(m["technical_smoke"])!=bool(args.technical_smoke): raise RuntimeError(f"causal audit failed {t['target_id']}")
        if not args.technical_smoke and m["semantic_hash"]!=t["semantic_hash"]: raise RuntimeError(f"causal semantic mismatch {t['target_id']}")
        if not args.technical_smoke:
            expected_rows = {x["task"]: int(x["n_rows"]) for x in reg["tasks"]}
            for task, rec in m["tasks"].items():
                if int(rec["rows"]) != expected_rows[task]:
                    raise RuntimeError(f"causal row-count mismatch {t['target_id']} {task}")
        artifacts.append({"type":"causal","id":t["target_id"],"manifest":str(p),"manifest_sha256":sha256_file(p)})
    summary_path=root/"summary"/"phase1_summary.json"; s=load_json(summary_path)
    if s["status"]!="PASS" or bool(s["technical_smoke"])!=bool(args.technical_smoke): raise RuntimeError("summary audit failed")
    if not args.technical_smoke:
        if (int(s["E1_rows"]), int(s["condition_layer_rows"]), int(s["task_layer_rows"])) != (60, 30, 150):
            raise RuntimeError(f"summary count mismatch: E1={s['E1_rows']} layer={s['condition_layer_rows']} tasklayer={s['task_layer_rows']}")
        if int(s["bootstrap_replicates"]) != 5000 or int(s["permutation_samples"]) != 100000:
            raise RuntimeError("statistical replicate count drift")
        if len(s["E5"]) != 180 or len(s["E6"]) != 180:
            raise RuntimeError(f"E5/E6 block count mismatch {len(s['E5'])}/{len(s['E6'])}")
    expected_counts={"collection":2 if args.technical_smoke else 15,"basis":2 if args.technical_smoke else 15,"causal":3 if args.technical_smoke else 30}
    counts={k:sum(a["type"]==k for a in artifacts) for k in expected_counts}
    if counts!=expected_counts: raise RuntimeError(f"artifact count mismatch {counts} != {expected_counts}")
    final={"status":"PASS","technical_smoke":bool(args.technical_smoke),"scientific_output":not args.technical_smoke,"counts":counts,"summary":str(summary_path),"summary_sha256":sha256_file(summary_path),"registry_sha256":sha256_file(ws/"registry"/"phase1_mechanism_pipeline_registry_v1.json"),"protocol_sha256":sha256_file(ws/"protocol"/"phase1_mechanism_contract_v1.json"),"artifacts":artifacts,"source_code_sha256":source_sha(),"legacy_discovery_result_reuse":False}
    if args.technical_smoke:
        atomic_json(root/"SMOKE_AUDIT.json",final); print("PHASE1_MECHANISM_FULLCHAIN_SMOKE_AUDIT_PASS=true")
    else:
        catalog=ws/"registry"/"artifact_catalog_phase1_mechanism_v1.json"
        if catalog.exists():
            old=load_json(catalog)
            if old!=final: raise RuntimeError(f"Refusing overwrite non-identical full catalog: {catalog}")
        else: atomic_json(catalog,final)
        freeze={"status":"PASS","scientific_verdict":"PHASE1_FIVE_MODEL_FIVE_TASK_TWO_CALIBRATION_E1_E6_PIPELINE_FROZEN","n_models":5,"n_tasks":5,"n_conditions":10,"n_causal_condition_layers":30,"artifact_catalog":str(catalog),"artifact_catalog_sha256":sha256_file(catalog),"legacy_discovery_result_reuse":False}
        atomic_json(ws/"manifests"/"phase1_mechanism_audit_v1.json",freeze); print("PHASE1_MECHANISM_FULL_AUDIT_PASS=true"); print("SCIENTIFIC_VERDICT=PHASE1_FIVE_MODEL_FIVE_TASK_TWO_CALIBRATION_E1_E6_PIPELINE_FROZEN")

if __name__=="__main__": main()
