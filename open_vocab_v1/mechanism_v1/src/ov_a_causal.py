#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, json, os
from pathlib import Path
import numpy as np
import torch
from ov_common import *


def load_shared(mode,tid):
    root=MECH/'bases'/mode/tid
    if load_json(root/'manifest.json').get('status')!='PASS':raise RuntimeError(f'shared basis not PASS {tid}')
    return torch.load(root/'bases.pt',map_location='cpu',weights_only=False)


def load_fisher(mode,model):
    root=MECH/'fisher'/mode/model
    if load_json(root/'manifest.json').get('status')!='PASS':raise RuntimeError(f'Fisher not PASS {model}')
    return torch.load(root/'fisher_bases.pt',map_location='cpu',weights_only=False)


def make_plan(shared,fisher,layer):
    sr=[int(shared['layers'][str(layer)][str(f)]['uncapped']['shared_k']) for f in range(5)]
    fr=[int(fisher['layers'][str(layer)][str(f)]['fisher95_rank']) for f in range(5)]
    return {'shared_rank_by_fold':sr,'fisher95_rank_by_fold':fr,'shared_fixed':[r for r in [16,32] if r<=min(sr)],'fisher_fixed':[r for r in [16,32,64] if r<=min(fr)]}



def planned_method_names(plan):
    names=[]
    for r in plan['shared_fixed']:
        names.append(f'quant_core_r{r}')
    for r in plan['fisher_fixed']:
        names.append(f'fisher_r{r}')
        if r in plan['shared_fixed']:
            names.append(f'fisher_r{r}_normmatch_core{r}')
    names.append('fisher95')
    for r in plan['shared_fixed']:
        names.append(f'quant_core_r{r}_minus_fisher95')
        names.append(f'quant_core_r{r}_minus_fisher95_normmatch')
    names.append('full_residual')
    return names

def fold_geometry_meta(B,F,plan):
    meta={'fisher95_rank':int(F.shape[1])}
    for r in plan['shared_fixed']:
        meta[f'overlap_core{r}_fisher95']=projector_overlap(B[:,:r],F)
    return meta


def build(delta,B,F,plan,geometry_meta):
    vals=[];names=[];meta=dict(geometry_meta)
    cores={}
    for r in plan['shared_fixed']:
        c=projection(delta,B[:,:r]); cores[r]=c; vals.append(c);names.append(f'quant_core_r{r}')
    for r in plan['fisher_fixed']:
        fr=projection(delta,F[:,:r]);vals.append(fr);names.append(f'fisher_r{r}')
        if r in cores:
            vals.append(match_norm(fr,float(cores[r].norm())));names.append(f'fisher_r{r}_normmatch_core{r}')
    ffull=projection(delta,F);vals.append(ffull);names.append('fisher95')
    for r in plan['shared_fixed']:
        c=cores[r]; orth=c-projection(c,F);vals.append(orth);names.append(f'quant_core_r{r}_minus_fisher95')
        vals.append(match_norm(orth,float(c.norm())));names.append(f'quant_core_r{r}_minus_fisher95_normmatch')
        meta[f'core{r}_norm']=float(c.norm());meta[f'core{r}_minus_fisher_norm']=float(orth.norm())
    vals.append(delta);names.append('full_residual')
    meta.update({'delta_norm':float(delta.norm()),'fisher95_projection_norm':float(ffull.norm())})
    return names,torch.stack(vals,0),meta


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cell-index',type=int,required=True);ap.add_argument('--mode',choices=['smoke','full'],required=True);ap.add_argument('--row-batch',type=int,default=8);ap.add_argument('--method-batch',type=int,default=1)
    args=ap.parse_args();reg=mechanism_registry();contract=mechanism_contract();
    if int(args.row_batch)!=int(contract['execution']['A_row_batch']) or int(args.method_batch)!=int(contract['execution']['A_method_batch']):raise RuntimeError(f'A execution batch drift: row={args.row_batch} method={args.method_batch}')
    cell=reg['cells'][args.cell_index]
    qz=cell['quantizer'];cid=cell['condition_id'];model=cell['model_tag'];layer=int(cell['layer']);fp_tid=cell['fp_target_id'];q_tid=cell['q_target_id']
    root=MECH/'A'/args.mode/qz/cid/f'layer_{layer}';mp=root/'manifest.json';worker_sha=sha256_file(__file__); code_sha=code_manifest_sha(); prov=frozen_provenance_shas()
    if mp.is_file():
        old=load_json(mp)
        if old.get('status')=='PASS' and old.get('worker_sha256')==worker_sha and old.get('mechanism_contract_sha256')==sha256_file(MECH_CONTRACT) and old.get('code_manifest_sha256')==code_sha and old.get('runtime_source_provenance_sha256')==prov['runtime_source_provenance_sha256'] and old.get('upstream_collection_integrity_sha256')==prov['upstream_collection_integrity_sha256']:
            print('A_REUSE_PASS=true',args.mode,cid,layer);return
        raise RuntimeError(f'existing non-reusable A artifact: {mp}')
    shared=load_shared(args.mode,fp_tid);fisher=load_fisher(args.mode,model);plan=make_plan(shared,fisher,layer);expected_names=planned_method_names(plan)
    qreg=get_quant_registry(qz);causal,pipe=load_quant_modules(qz);target=get_causal_target(qreg,cid,layer);fp,q,tok,_me,_=causal.load_models(qreg,target);fp.eval();q.eval();fp.config.use_cache=False;q.config.use_cache=False
    if tok.pad_token_id is None:
        if tok.eos_token_id is None:raise RuntimeError('no pad/eos')
        tok.pad_token=tok.eos_token
    pad_id=int(tok.pad_token_id);task_manifest={};geometry_cache={}
    try:
      for task in TASKS:
        fc=load_collection(fp_tid,task);qc=load_collection(q_tid,task)
        if fc['row_ids']!=qc['row_ids']:raise RuntimeError(f'row mismatch {task}')
        folds=aligned_folds(task,fc['row_ids']);tc=load_token_cache(model,task)
        if tc['row_ids']!=fc['row_ids']:raise RuntimeError(f'token cache row mismatch {task}')
        fp_pred=fc['behavior']['pred_token_id'].numpy().astype(np.int64);q_pred=qc['behavior']['pred_token_id'].numpy().astype(np.int64);flips=np.nonzero(fp_pred!=q_pred)[0].astype(np.int64)
        if args.mode=='smoke':
            limit=int(contract['smoke']['causal_max_flips_per_task']); flips=stratified_limit_indices(flips,folds,limit)
        fps=fc['states'][layer].float();qs=qc['states'][layer].float();rows=[];meta=[];names=list(expected_names)
        if len(flips):
            assert_zero_patch_baseline(q,pipe,tc['token_lists'],flips.tolist(),layer,pad_id,int(fps.shape[1]),q_pred,args.row_batch,f'A {cid} layer={layer} task={task} side=Q')
            assert_zero_patch_baseline(fp,pipe,tc['token_lists'],flips.tolist(),layer,pad_id,int(fps.shape[1]),fp_pred,args.row_batch,f'A {cid} layer={layer} task={task} side=FP')
        for idx in flips:
            f=folds[int(idx)];B=shared['layers'][str(layer)][str(f)]['uncapped']['basis'].float();F=fisher['layers'][str(layer)][str(f)]['basis'].float();gkey=int(f)
            if gkey not in geometry_cache: geometry_cache[gkey]=fold_geometry_meta(B,F,plan)
            n,p,m=build((fps[int(idx)]-qs[int(idx)]).float(),B,F,plan,geometry_cache[gkey])
            if n!=names:raise RuntimeError(f'A method identity drift: {n} != {names}')
            rows.append(p);meta.append(m)
        if rows:
            P=torch.stack(rows,0)
            qout=run_o1_aligned_patch_subset(
                q,pipe,tc['token_lists'],flips.tolist(),layer,P,pad_id,
                source_batch_size=int(args.row_batch),method_batch=int(args.method_batch)
            )
            fout=run_o1_aligned_patch_subset(
                fp,pipe,tc['token_lists'],flips.tolist(),layer,-P,pad_id,
                source_batch_size=int(args.row_batch),method_batch=int(args.method_batch)
            )
        else:
            # Frozen protocol: a task/condition with zero natural flips is NA,
            # not an engineering failure. Preserve method identities and emit
            # empty causal outputs so downstream aggregation can record NA.
            P=torch.empty((0,len(names),fps.shape[1]),dtype=torch.float32)
            qout=torch.empty((0,len(names)),dtype=torch.int32);fout=torch.empty_like(qout)
        payload={'format':'open_vocab_A_fisher_causal_v1','mode':args.mode,'quantizer':qz,'condition_id':cid,'model_tag':model,'layer':layer,'depth_index':cell['depth_index'],'task':task,'all_row_ids':fc['row_ids'],'analysis_folds':folds,'fp_pred':torch.from_numpy(fp_pred.astype(np.int32)),'q_pred':torch.from_numpy(q_pred.astype(np.int32)),'flip_row_indices':torch.from_numpy(flips),'all_natural_flip_count':int((fp_pred!=q_pred).sum()),'method_names':names,'q_patched_pred':qout,'fp_patched_pred':fout,'patch_meta':meta,'plan':plan}
        p=root/task/'causal.pt';save_torch(p,payload);task_manifest[task]={'rows_total':len(fp_pred),'natural_flips_total':int((fp_pred!=q_pred).sum()),'causal_flips':len(flips),'filtered_flip_zero_patch_q_mismatches':0,'filtered_flip_zero_patch_fp_mismatches':0,'path':str(p),'sha256':sha256_file(p)}
        print(json.dumps({'event':'A_task','mode':args.mode,'condition':cid,'layer':layer,'task':task,**task_manifest[task]}),flush=True)
        del P,qout,fout,payload,fps,qs,fc,qc;gc.collect();torch.cuda.empty_cache()
    finally:
      del q,fp;gc.collect();torch.cuda.empty_cache()
    manifest={'status':'PASS','artifact_type':'open_vocab_A_fisher_causal','mode':args.mode,'quantizer':qz,'condition_id':cid,'model_tag':model,'layer':layer,'depth_index':cell['depth_index'],'plan':plan,'tasks':task_manifest,'mechanism_contract_sha256':sha256_file(MECH_CONTRACT),'worker_sha256':worker_sha,'code_manifest_sha256':code_sha,**prov,'gpu':gpu_name(),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'slurm_array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID')}
    save_json(mp,manifest);print('A_FISHER_CAUSAL_PASS=true',args.mode,cid,layer)

if __name__=='__main__':main()
