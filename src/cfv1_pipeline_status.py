#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, subprocess
from pathlib import Path
from cfv1_pipeline_common import load_json

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workspace',required=True); args=ap.parse_args(); ws=Path(args.workspace).resolve(); p=ws/'manifests'/'phase1_pipeline_latest_submission.json'
    if not p.is_file(): raise FileNotFoundError(p)
    plan=load_json(p); print(json.dumps({'run_id':plan['run_id'],'cache':plan['cache'],'jobs':plan['jobs'],'final_audit_job':plan['final_audit_job']},indent=2))
    ids=list(dict.fromkeys(plan['jobs'].values()))
    if ids:
        cmd=['sacct','-j',','.join(ids),'-X','--format=JobID,JobName%28,State,ExitCode,Elapsed,NodeList%20']
        print('\n=== SLURM ==='); subprocess.run(cmd,check=False)
    root=ws/'outputs'/'phase1_mechanism_v1'
    counts={
      'collection_manifests':len(list((root/'collection').glob('*/manifest.json'))) if (root/'collection').exists() else 0,
      'basis_manifests':len(list((root/'basis').glob('*/manifest.json'))) if (root/'basis').exists() else 0,
      'causal_manifests':len(list((root/'causal').glob('*/layer_*/manifest.json'))) if (root/'causal').exists() else 0,
      'summary_exists':(root/'summary'/'phase1_summary.json').is_file(),
      'final_audit_exists':(ws/'manifests'/'phase1_mechanism_audit_v1.json').is_file(),
    }
    print('\n=== ARTIFACT COUNTS ==='); print(json.dumps(counts,indent=2)); print('PHASE1_PIPELINE_STATUS_CHECK_COMPLETE=true')
if __name__=='__main__': main()
