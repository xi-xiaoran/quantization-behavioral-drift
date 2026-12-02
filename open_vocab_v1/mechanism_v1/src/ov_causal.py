#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, json, os
from pathlib import Path
import numpy as np
import torch
from ov_common import *


def load_bases(mode,tid):
    root=MECH/'bases'/mode/tid
    m=load_json(root/'manifest.json')
    if m.get('status')!='PASS': raise RuntimeError(f'basis not PASS {mode} {tid}')
    return torch.load(root/'bases.pt',map_location='cpu',weights_only=False)


def plans(fp_basis,layer):
    ur=[int(fp_basis['layers'][str(layer)][str(f)]['uncapped']['shared_k']) for f in range(5)]
    cr=[int(fp_basis['layers'][str(layer)][str(f)]['cap48']['shared_k']) for f in range(5)]
    return {
      'uncapped_rank_by_fold':ur,'cap48_rank_by_fold':cr,
      'e5_prefix':choose_available(RANK_GRID,ur),
      'e5_random':choose_available(RAND_RANKS,ur),
      'e6':choose_available(NEC_RANKS,ur),
      'B_prefix':choose_available(CAP48_RANK_GRID,cr),
    }


def build_main(delta,Bf,Bq,ambient_specs):
    shared=projection(delta,Bf); sn=float(shared.norm())
    comp=match_norm(delta-shared,sn); qsh=match_norm(projection(delta,Bq),sn)
    vals=[torch.zeros_like(delta),shared,comp,qsh]
    d,K=Bf.shape
    for seed in AMBIENT_RANDOM_SEEDS:
        spec=ambient_specs.get(str(seed))
        if not spec or int(spec.get('target_rank',-1))!=int(K):
            raise RuntimeError(f'missing/mismatched frozen ambient random basis seed={seed} rank={K}')
        R=spec['basis'].float(); use_complement=bool(spec['use_complement'])
        rp=(delta-projection(delta,R)) if use_complement else projection(delta,R)
        vals.append(match_norm(rp,sn))
    vals.append(delta)
    return torch.stack(vals,0),sn,float(delta.norm())


def build_e5(delta,fold,B,layer,plan,rotation_cache):
    vals=[]; names=[]; K=B.shape[1]
    for r in plan['e5_prefix']:
        core=projection(delta,B[:,:r]); vals.append(core); names.append(f'prefix_r{r}')
        if r in plan['e5_random']:
            cn=float(core.norm())
            for seed in WITHIN_SHARED_RANDOM_SEEDS:
                key=(int(fold),int(K),int(r),int(seed))
                if key not in rotation_cache:
                    R=random_subspace_coeff(K,r,4242000+layer*10000+int(fold)*100+int(seed)); rotation_cache[key]=B@R
                vals.append(match_norm(projection(delta,rotation_cache[key]),cn)); names.append(f'rand{seed}_r{r}')
    vals.append(projection(delta,B)); names.append('full_shared')
    return names,torch.stack(vals,0)


def build_e6(delta,fold,B,layer,plan,rotation_cache):
    vals=[]; names=[]; meta={}; K=B.shape[1]
    for r in plan['e6']:
        core=projection(delta,B[:,:r]); cn=float(core.norm()); rem=delta-core
        vals.append(rem); names.append(f'remainder_r{r}')
        meta[str(r)]={'core_norm':cn,'remainder_norm':float(rem.norm()),'full_residual_norm':float(delta.norm())}
        for seed in WITHIN_SHARED_RANDOM_SEEDS:
            key=(int(fold),int(K),int(r),int(seed))
            if key not in rotation_cache:
                R=random_subspace_coeff(K,r,4242000+layer*10000+int(fold)*100+int(seed)); rotation_cache[key]=B@R
            removed=match_norm(projection(delta,rotation_cache[key]),cn)
            vals.append(delta-removed); names.append(f'randrem{seed}_r{r}')
    return names,(torch.stack(vals,0) if vals else torch.empty(0,delta.numel())),meta


def build_B(delta,B,plan):
    vals=[]; names=[]
    for r in plan['B_prefix']:
        vals.append(projection(delta,B[:,:r])); names.append(f'cap48_prefix_r{r}')
    vals.append(projection(delta,B)); names.append('cap48_full_shared')
    return names,torch.stack(vals,0)


def patch_rows(model,pipe,token_lists,global_indices,patch_rows,layer,pad_id,method_batch,row_batch):
    # Reconstruct the exact contiguous O1 source-order batch for every selected
    # row.  Sparse smoke/flip subsets must never be compacted into new batches.
    return run_o1_aligned_patch_subset(
        model,pipe,token_lists,global_indices,layer,patch_rows,pad_id,
        source_batch_size=int(row_batch),method_batch=int(method_batch)
    )


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cell-index',type=int,required=True); ap.add_argument('--mode',choices=['smoke','full'],required=True); ap.add_argument('--row-batch',type=int,default=8); ap.add_argument('--method-batch',type=int,default=1)
    args=ap.parse_args(); reg=mechanism_registry(); contract=mechanism_contract();
    if int(args.row_batch)!=int(contract['execution']['causal_row_batch']) or int(args.method_batch)!=int(contract['execution']['causal_method_batch']): raise RuntimeError(f'causal execution batch drift: row={args.row_batch} method={args.method_batch}')
    cell=reg['cells'][args.cell_index]
    qz=cell['quantizer']; cid=cell['condition_id']; model=cell['model_tag']; layer=int(cell['layer']); fp_tid=cell['fp_target_id']; q_tid=cell['q_target_id']
    outroot=MECH/'causal'/args.mode/qz/cid/f'layer_{layer}'; mp=outroot/'manifest.json'; worker_sha=sha256_file(__file__); code_sha=code_manifest_sha(); prov=frozen_provenance_shas()
    if mp.is_file():
        old=load_json(mp)
        if old.get('status')=='PASS' and old.get('worker_sha256')==worker_sha and old.get('mechanism_contract_sha256')==sha256_file(MECH_CONTRACT) and old.get('code_manifest_sha256')==code_sha and old.get('runtime_source_provenance_sha256')==prov['runtime_source_provenance_sha256'] and old.get('upstream_collection_integrity_sha256')==prov['upstream_collection_integrity_sha256']:
            print('CAUSAL_REUSE_PASS=true',args.mode,cid,layer); return
        raise RuntimeError(f'existing non-reusable causal artifact: {mp}')
    fp_basis=load_bases(args.mode,fp_tid); q_basis=load_bases(args.mode,q_tid); plan=plans(fp_basis,layer)
    qreg=get_quant_registry(qz); causal,pipe=load_quant_modules(qz); target=get_causal_target(qreg,cid,layer)
    fp,q,tok,_me,_=causal.load_models(qreg,target); fp.eval();q.eval();fp.config.use_cache=False;q.config.use_cache=False
    if tok.pad_token_id is None:
        if tok.eos_token_id is None: raise RuntimeError('no pad/eos')
        tok.pad_token=tok.eos_token
    pad_id=int(tok.pad_token_id); task_manifest={}; rotation_cache={}
    try:
      for task in TASKS:
        fc=load_collection(fp_tid,task); qc=load_collection(q_tid,task)
        if fc['row_ids']!=qc['row_ids']: raise RuntimeError(f'row mismatch {task}')
        folds=aligned_folds(task,fc['row_ids']); tc=load_token_cache(model,task)
        if tc['row_ids']!=fc['row_ids']: raise RuntimeError(f'token cache row mismatch {task}')
        toks=tc['token_lists']; fp_pred=fc['behavior']['pred_token_id'].numpy().astype(np.int64); q_pred=qc['behavior']['pred_token_id'].numpy().astype(np.int64)
        flip_all=np.nonzero(fp_pred!=q_pred)[0].astype(np.int64); stable_all=np.nonzero(fp_pred==q_pred)[0].astype(np.int64)
        if args.mode=='smoke':
            mf=int(contract['smoke']['causal_max_flips_per_task']); ms=int(contract['smoke']['causal_max_stable_per_task'])
            flip_idx=stratified_limit_indices(flip_all,folds,mf); stable_idx=stratified_limit_indices(stable_all,folds,ms); main_idx=np.asarray(sorted(set(flip_idx.tolist()+stable_idx.tolist())),dtype=np.int64)
        else:
            flip_idx=flip_all; stable_idx=stable_all; main_idx=np.arange(len(fp_pred),dtype=np.int64)
        fps=fc['states'][layer].float(); qs=qc['states'][layer].float()
        # Main E3/E4, all formal rows (or selected smoke rows).
        main_p=[]; shared_norm=[]; residual_norm=[]
        for idx in main_idx:
            f=folds[int(idx)]; fold_payload=fp_basis['layers'][str(layer)][str(f)]; Bf=fold_payload['uncapped']['basis'].float(); Bq=q_basis['layers'][str(layer)][str(f)]['uncapped']['basis'].float(); d=(fps[int(idx)]-qs[int(idx)]).float()
            p,sn,rn=build_main(d,Bf,Bq,fold_payload.get('ambient_random',{})); main_p.append(p); shared_norm.append(sn); residual_norm.append(rn)
        main_p=torch.stack(main_p,0); main_q=patch_rows(q,pipe,toks,main_idx.tolist(),main_p,layer,pad_id,args.method_batch,args.row_batch); main_f=patch_rows(fp,pipe,toks,main_idx.tolist(),-main_p,layer,pad_id,args.method_batch,args.row_batch)
        # Engineering invariant embedded in the exact same patch grid: a zero
        # patch must reproduce the frozen O1 full-vocabulary argmax baseline.
        # Selected rows are replayed inside their original contiguous O1 batch
        # blocks, with zero patches on unselected companion rows.
        q0=(main_q[:,0].numpy().astype(np.int64)!=q_pred[main_idx]); f0=(main_f[:,0].numpy().astype(np.int64)!=fp_pred[main_idx])
        if int(q0.sum()) or int(f0.sum()):
            raise RuntimeError(f'patch-engine zero baseline mismatch {cid} layer={layer} task={task}: q={int(q0.sum())}/{len(main_idx)} fp={int(f0.sum())}/{len(main_idx)}')
        # E5/E6/B only on natural flips.  They are replayed inside original O1
        # batch blocks; first require a zero patch to reproduce the exact frozen
        # O1 argmax on every selected flip for BOTH Q and FP.
        if len(flip_idx):
            assert_zero_patch_baseline(q,pipe,toks,flip_idx.tolist(),layer,pad_id,int(fps.shape[1]),q_pred,args.row_batch,f'{cid} layer={layer} task={task} side=Q')
            assert_zero_patch_baseline(fp,pipe,toks,flip_idx.tolist(),layer,pad_id,int(fps.shape[1]),fp_pred,args.row_batch,f'{cid} layer={layer} task={task} side=FP')
        e5_rows=[];e6_rows=[];b_rows=[];e6_meta=[]; e5_names=e6_names=b_names=None
        for idx in flip_idx:
            f=folds[int(idx)]; d=(fps[int(idx)]-qs[int(idx)]).float(); Bu=fp_basis['layers'][str(layer)][str(f)]['uncapped']['basis'].float(); Bc=fp_basis['layers'][str(layer)][str(f)]['cap48']['basis'].float()
            n,p=build_e5(d,f,Bu,layer,plan,rotation_cache); n6,p6,m6=build_e6(d,f,Bu,layer,plan,rotation_cache); nb,pb=build_B(d,Bc,plan)
            if e5_names is None:e5_names=n
            if e6_names is None:e6_names=n6
            if b_names is None:b_names=nb
            if n!=e5_names or n6!=e6_names or nb!=b_names: raise RuntimeError('method identity drift')
            e5_rows.append(p); e6_rows.append(p6); b_rows.append(pb); e6_meta.append(m6)
        def run_pair(rows,names):
            if not rows:return torch.empty((0,0),dtype=torch.int32),torch.empty((0,0),dtype=torch.int32)
            P=torch.stack(rows,0); return patch_rows(q,pipe,toks,flip_idx.tolist(),P,layer,pad_id,args.method_batch,args.row_batch),patch_rows(fp,pipe,toks,flip_idx.tolist(),-P,layer,pad_id,args.method_batch,args.row_batch)
        e5_q,e5_f=run_pair(e5_rows,e5_names or []); e6_q,e6_f=run_pair(e6_rows,e6_names or []); b_q,b_f=run_pair(b_rows,b_names or [])
        payload={'format':'open_vocab_mechanism_causal_E3_E6_B_v1','mode':args.mode,'quantizer':qz,'condition_id':cid,'model_tag':model,'layer':layer,'depth_index':cell['depth_index'],'task':task,'all_row_ids':fc['row_ids'],'analysis_folds':folds,'fp_pred':torch.from_numpy(fp_pred.astype(np.int32)),'q_pred':torch.from_numpy(q_pred.astype(np.int32)),'main_row_indices':torch.from_numpy(main_idx),'main_method_names':MAIN_METHODS,'main_q_pred':main_q,'main_fp_pred':main_f,'shared_norm':torch.tensor(shared_norm),'full_residual_norm':torch.tensor(residual_norm),'flip_row_indices':torch.from_numpy(flip_idx),'all_natural_flip_count':int(len(flip_all)),'e5_method_names':e5_names or [],'e5_q_pred':e5_q,'e5_fp_pred':e5_f,'e5_plan':plan,'e6_method_names':e6_names or [],'e6_q_pred':e6_q,'e6_fp_pred':e6_f,'e6_meta':e6_meta,'B_method_names':b_names or [],'B_q_pred':b_q,'B_fp_pred':b_f,'stable_row_indices':torch.from_numpy(stable_idx)}
        p=outroot/task/'causal.pt'; save_torch(p,payload); task_manifest[task]={'rows_total':len(fp_pred),'main_rows':len(main_idx),'natural_flips_total':len(flip_all),'causal_flips':len(flip_idx),'stable_rows_total':len(stable_all),'zero_patch_q_mismatches':0,'zero_patch_fp_mismatches':0,'filtered_flip_zero_patch_q_mismatches':0,'filtered_flip_zero_patch_fp_mismatches':0,'path':str(p),'sha256':sha256_file(p)}
        print(json.dumps({'event':'causal_task','mode':args.mode,'condition':cid,'layer':layer,'task':task,**task_manifest[task]}),flush=True)
        del payload,main_p,main_q,main_f,e5_q,e5_f,e6_q,e6_f,b_q,b_f,fps,qs,fc,qc; gc.collect(); torch.cuda.empty_cache()
    finally:
      del q,fp; gc.collect(); torch.cuda.empty_cache()
    manifest={'status':'PASS','artifact_type':'open_vocab_mechanism_E3_E6_B','mode':args.mode,'quantizer':qz,'condition_id':cid,'model_tag':model,'layer':layer,'depth_index':cell['depth_index'],'plan':plan,'tasks':task_manifest,'mechanism_contract_sha256':sha256_file(MECH_CONTRACT),'worker_sha256':worker_sha,'code_manifest_sha256':code_sha,**prov,'gpu':gpu_name(),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'slurm_array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID')}
    save_json(mp,manifest); print('CAUSAL_E3_E6_B_PASS=true',args.mode,cid,layer)

if __name__=='__main__':main()
