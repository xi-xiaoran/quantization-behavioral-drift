#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from cfv1_pipeline_common import atomic_json, load_json


def run(cmd):
    print("+", " ".join(map(str,cmd)), flush=True)
    subprocess.run([str(x) for x in cmd], check=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--workspace",required=True); ap.add_argument("--rows-per-task",type=int,default=25); args=ap.parse_args(); ws=Path(args.workspace).resolve(); reg=load_json(ws/"registry"/"phase1_mechanism_pipeline_registry_v1.json"); py=sys.executable; src=ws/"src"; job=os.environ.get("SLURM_JOB_ID",f"pid{os.getpid()}"); root=ws/"outputs"/"phase1_mechanism_smoke_v1"/f"job_{job}"; root.mkdir(parents=True,exist_ok=False)
    c=reg["conditions"][0]; model=c["model_tag"]; cid=c["condition_id"]; fp_tid=f"fp__{model}"; q_tid=f"q__{cid}"
    atomic_json(root/"smoke_plan.json",{"status":"RUNNING","scientific_output":False,"condition_id":cid,"model_tag":model,"rows_per_task":args.rows_per_task,"layers":next(x["selected_layers"] for x in reg["models"] if x["model_tag"]==model),"purpose":"full-chain engineering smoke using the same collection/basis/causal/aggregate/audit implementations as full Phase-1"})
    for tid in (fp_tid,q_tid):
        run([py,src/"cfv1_collect.py","--workspace",ws,"--target-id",tid,"--smoke-rows-per-task",args.rows_per_task,"--batch-size","8","--output-root",root])
    for tid in (fp_tid,q_tid):
        run([py,src/"cfv1_fit_basis.py","--workspace",ws,"--target-id",tid,"--input-root",root,"--output-root",root,"--technical-smoke"])
    targets=[x for x in reg["causal_targets"] if x["condition_id"]==cid]
    if len(targets)!=3: raise RuntimeError("expected 3 smoke causal layers")
    for t in targets:
        run([py,src/"cfv1_causal.py","--workspace",ws,"--target-id",t["target_id"],"--input-root",root,"--output-root",root,"--technical-smoke","--smoke-ranks","1,2,4,8","--row-batch","2","--method-batch","8"])
    run([py,src/"cfv1_aggregate.py","--workspace",ws,"--input-root",root,"--output-root",root,"--technical-smoke"])
    run([py,src/"cfv1_audit.py","--workspace",ws,"--input-root",root,"--technical-smoke"])
    plan=load_json(root/"smoke_plan.json"); plan["status"]="PASS"; plan["audit"] = str(root/"SMOKE_AUDIT.json"); atomic_json(root/"smoke_plan.json",plan)
    print("PHASE1_MECHANISM_FULLCHAIN_SMOKE_PASS=true"); print("smoke_root=",root); print("scientific_output=false")

if __name__=="__main__": main()
