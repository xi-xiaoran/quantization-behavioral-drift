#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, json, math, os
from pathlib import Path
import torch
from ov_common import *


def materialize(pooled_basis, rel, k, cap):
    tau=0.10/float(k)
    support=(rel>=tau).sum(0)>=3
    idx=torch.nonzero(support,as_tuple=False).flatten()
    precap=int(idx.numel()); cap_hit=False
    if cap is not None and idx.numel()>cap:
        cap_hit=True
        score=rel[:,idx].amin(0)
        idx=idx[torch.argsort(score,descending=True)[:cap]].sort().values
    B=(pooled_basis[:,idx].detach().cpu().float().contiguous()
       if idx.numel() else torch.empty(pooled_basis.shape[0],0,dtype=torch.float32))
    return {'basis':B,'candidate_pca_k':int(k),'precap_shared_k':precap,'shared_k':int(idx.numel()),'tau':tau,'cap_hit':cap_hit,'indices':idx.detach().cpu().to(torch.int32),'relative_variance_selected':rel[:,idx].detach().cpu().float() if idx.numel() else torch.empty(3,0)}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--target-index',type=int,required=True); ap.add_argument('--mode',choices=['smoke','full'],required=True)
    args=ap.parse_args(); reg=mechanism_registry(); contract=mechanism_contract(); target=reg['basis_targets'][args.target_index]
    tid=target['target_id']; layers=[int(x) for x in target['selected_layers']]
    root=MECH/'bases'/args.mode/tid; mp=root/'manifest.json'; worker_sha=sha256_file(__file__); code_sha=code_manifest_sha(); prov=frozen_provenance_shas()
    if mp.is_file():
        old=load_json(mp)
        if old.get('status')=='PASS' and old.get('worker_sha256')==worker_sha and old.get('mechanism_contract_sha256')==sha256_file(MECH_CONTRACT) and old.get('code_manifest_sha256')==code_sha and old.get('runtime_source_provenance_sha256')==prov['runtime_source_provenance_sha256'] and old.get('upstream_collection_integrity_sha256')==prov['upstream_collection_integrity_sha256']:
            print('BASIS_REUSE_PASS=true',args.mode,tid); return
        raise RuntimeError(f'existing non-reusable basis artifact: {mp}')
    device=torch.device('cuda:0'); task_payload={}; task_indices={}
    for task in TASKS:
        c=load_collection(tid,task); folds=aligned_folds(task,c['row_ids'])
        if args.mode=='smoke': idx=select_smoke_indices(c['row_ids'],folds,int(contract['smoke']['basis_rows_per_fold_per_task']))
        else: idx=list(range(len(c['row_ids'])))
        task_payload[task]=(c,folds); task_indices[task]=idx
    out={'format':'open_vocab_mechanism_shared_basis_v1','mode':args.mode,'target_id':tid,'side':target['side'],'model_tag':target['model_tag'],'quantizer':target['quantizer'],'condition_id':target['condition_id'],'layers':{}}
    rank_manifest={}
    for layer in layers:
        out['layers'][str(layer)]={}; rank_manifest[str(layer)]={}
        for fold in range(5):
            centered={}; scaled=[]; d=None
            for task in TASKS:
                c,folds=task_payload[task]; all_idx=task_indices[task]
                idx=[i for i in all_idx if int(folds[i])!=fold]
                x=c['states'][layer][idx].float().contiguous()
                if x.shape[0]<10: raise RuntimeError(f'too few rows {tid} {task} fold={fold}')
                if d is None:d=x.shape[1]
                if x.shape[1]!=d:raise RuntimeError('hidden dim mismatch')
                z=x-x.mean(0); centered[task]=z; scaled.append(z/math.sqrt(float(z.shape[0])))
            pooled=torch.cat(scaled,0).to(device=device,dtype=torch.float32)
            if not torch.isfinite(pooled).all(): raise RuntimeError(f'non-finite pooled basis matrix {tid} layer={layer} fold={fold}')
            torch.manual_seed(SEED+layer*100+fold); torch.cuda.manual_seed_all(SEED+layer*100+fold)
            _u,s,vh=torch.linalg.svd(pooled,full_matrices=False)
            if not torch.isfinite(s).all(): raise RuntimeError(f'non-finite singular values {tid} layer={layer} fold={fold}')
            var=s.square(); total=var.sum()
            if not torch.isfinite(total) or float(total)<=0: raise RuntimeError(f'non-positive basis variance {tid} layer={layer} fold={fold}')
            cum=torch.cumsum(var,0)/total
            k=int(torch.searchsorted(cum,torch.tensor(0.95,device=device,dtype=cum.dtype)).item())+1
            k=max(1,min(k,vh.shape[0])); PB=vh[:k].T.contiguous()
            rels=[]
            for task in TASKS:
                proj=centered[task].to(device=device,dtype=torch.float32)@PB
                vv=proj.var(0,unbiased=False); rels.append(vv/vv.sum().clamp_min(1e-12))
            rel=torch.stack(rels,0)
            unc=materialize(PB,rel,k,None); cap=materialize(PB,rel,k,48)
            if unc['shared_k']<=0: raise RuntimeError(f'zero uncapped shared rank {tid} layer={layer} fold={fold}')
            ambient_random={}
            if target['side']=='fp':
                d_ambient=int(PB.shape[0]); K_ambient=int(unc['shared_k'])
                for seed in AMBIENT_RANDOM_SEEDS:
                    use_complement=bool(K_ambient>d_ambient//2); qdim=int(d_ambient-K_ambient if use_complement else K_ambient)
                    Qr=random_orthonormal_basis(d_ambient,qdim,SEED+layer*100000+fold*1000+int(seed))
                    ambient_random[str(seed)]={'use_complement':use_complement,'basis':Qr,'target_rank':K_ambient,'stored_rank':qdim}
            payload={'uncapped':unc,'cap48':cap,'ambient_random':ambient_random,'candidate_variance_95':float(cum[k-1].detach().cpu()),'training_rows_by_task':{t:len([i for i in task_indices[t] if int(task_payload[t][1][i])!=fold]) for t in TASKS}}
            out['layers'][str(layer)][str(fold)]=payload
            rank_manifest[str(layer)][str(fold)]={'uncapped':unc['shared_k'],'cap48':cap['shared_k'],'candidate_k':k,'precap':unc['precap_shared_k'],'cap_hit':cap['cap_hit']}
            print(json.dumps({'event':'basis','mode':args.mode,'target':tid,'layer':layer,'fold':fold,**rank_manifest[str(layer)][str(fold)]}),flush=True)
            del pooled,_u,s,vh,var,cum,PB,rel,rels,centered,scaled; gc.collect(); torch.cuda.empty_cache()
    bp=root/'bases.pt'; save_torch(bp,out)
    manifest={'status':'PASS','artifact_type':'open_vocab_mechanism_shared_basis','mode':args.mode,'target_id':tid,'model_tag':target['model_tag'],'side':target['side'],'layers':rank_manifest,'basis_path':str(bp),'basis_sha256':sha256_file(bp),'mechanism_contract_sha256':sha256_file(MECH_CONTRACT),'worker_sha256':worker_sha,'code_manifest_sha256':code_sha,**prov,'gpu':gpu_name(),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'slurm_array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID')}
    save_json(mp,manifest); print('BASIS_PASS=true',args.mode,tid)

if __name__=='__main__':main()
