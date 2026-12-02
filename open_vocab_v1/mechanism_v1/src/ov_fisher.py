#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, json, math, os
from pathlib import Path
import torch
from ov_common import *


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model-index',type=int,required=True); ap.add_argument('--mode',choices=['smoke','full'],required=True); ap.add_argument('--row-batch',type=int,default=4)
    args=ap.parse_args(); reg=mechanism_registry(); contract=mechanism_contract();
    if int(args.row_batch)!=int(contract['execution']['fisher_row_batch']): raise RuntimeError(f'Fisher execution batch drift: {args.row_batch}')
    mm=reg['models'][args.model_index]
    model_tag=mm['model_tag']; layers=[int(x) for x in mm['selected_layers']]; cid=mm['gptq_anchor_condition_id']
    root=MECH/'fisher'/args.mode/model_tag; mp=root/'manifest.json'; worker_sha=sha256_file(__file__); code_sha=code_manifest_sha(); prov=frozen_provenance_shas()
    if mp.is_file():
        old=load_json(mp)
        if old.get('status')=='PASS' and old.get('worker_sha256')==worker_sha and old.get('mechanism_contract_sha256')==sha256_file(MECH_CONTRACT) and old.get('code_manifest_sha256')==code_sha and old.get('runtime_source_provenance_sha256')==prov['runtime_source_provenance_sha256'] and old.get('upstream_collection_integrity_sha256')==prov['upstream_collection_integrity_sha256']:
            print('FISHER_REUSE_PASS=true',args.mode,model_tag); return
        raise RuntimeError(f'existing non-reusable Fisher artifact: {mp}')
    qreg=get_quant_registry('gptq'); causal,pipe=load_quant_modules('gptq'); target=get_causal_target(qreg,cid,layers[-1])
    fp,q,tok,_me,_=causal.load_models(qreg,target); del q; gc.collect(); torch.cuda.empty_cache(); fp.eval(); fp.config.use_cache=False; fp.requires_grad_(False)
    if tok.pad_token_id is None:
        if tok.eos_token_id is None: raise RuntimeError('no pad/eos')
        tok.pad_token=tok.eos_token
    pad_id=int(tok.pad_token_id); device=next(p.device for p in fp.parameters() if p.device.type!='meta'); blocks=pipe.get_transformer_layers(fp)
    score_payload={}; task_manifest={}
    try:
      for task in TASKS:
        tc=load_token_cache(model_tag,task); folds=aligned_folds(task,tc['row_ids'])
        if args.mode=='smoke': sel=select_smoke_indices(tc['row_ids'],folds,int(contract['smoke']['fisher_rows_per_fold_per_task']))
        else: sel=list(range(len(tc['row_ids'])))
        token_lists=[tc['token_lists'][i] for i in sel]; row_ids=[tc['row_ids'][i] for i in sel]; sfolds=[folds[i] for i in sel]
        parts={layer:[] for layer in layers}; sampled=[]; rb=max(1,args.row_batch)
        for st in range(0,len(sel),rb):
            en=min(len(sel),st+rb); toks=token_lists[st:en]; ids,mask,pos=pad_batch(toks,pad_id,device); B=len(toks); ar=torch.arange(B,device=device)
            captures={}; handles=[]
            for li,layer in enumerate(layers):
                block=blocks[layer]
                if li==0:
                    def make_first(lid):
                        def hook(_module,hargs,hkwargs):
                            if hargs:
                                x=hargs[0].detach().requires_grad_(True); captures[lid]=x
                                return (x,)+tuple(hargs[1:]),hkwargs
                            kw=dict(hkwargs); x=kw['hidden_states'].detach().requires_grad_(True); captures[lid]=x; kw['hidden_states']=x
                            return hargs,kw
                        return hook
                    h=block.register_forward_pre_hook(make_first(layer),with_kwargs=True)
                else:
                    def make_hook(lid):
                        def hook(_module,hargs,hkwargs):
                            captures[lid]=hargs[0] if hargs else hkwargs['hidden_states']
                        return hook
                    h=block.register_forward_pre_hook(make_hook(layer),with_kwargs=True)
                handles.append(h)
            try:
                with torch.enable_grad():
                    out=fp(input_ids=ids,attention_mask=mask,use_cache=False,output_hidden_states=False,return_dict=True)
                    logits=out.logits[ar,pos].float()
                    if not torch.isfinite(logits).all(): raise RuntimeError(f'non-finite Fisher logits {model_tag} {task} rows={st}:{en}')
                    probs=torch.softmax(logits.detach(),dim=-1)
                    if not torch.isfinite(probs).all(): raise RuntimeError(f'non-finite Fisher probabilities {model_tag} {task} rows={st}:{en}')
                    # One categorical Monte-Carlo Fisher sample per source row.
                    # Seed by immutable row_id, not batch offset, so the scientific
                    # sample is invariant to row_batch and smoke/full chunking.
                    ys=[]
                    for bi,rid in enumerate(row_ids[st:en]):
                        g=torch.Generator(device=device)
                        g.manual_seed(stable_hash(f'fisher|{model_tag}|{task}|{rid}'))
                        ys.append(torch.multinomial(probs[bi],1,generator=g).squeeze(0))
                    y=torch.stack(ys,0).long()
                    logp=torch.log_softmax(logits,dim=-1); scalar=logp[ar,y].sum()
                    xs=[captures[layer] for layer in layers]
                    gs=torch.autograd.grad(scalar,xs,retain_graph=False,create_graph=False,allow_unused=False)
                    for layer,grad in zip(layers,gs):
                        gfinal=grad[ar,pos].detach().float()
                        if not torch.isfinite(gfinal).all(): raise RuntimeError(f'non-finite Fisher score {model_tag} {task} layer={layer} rows={st}:{en}')
                        parts[layer].append(gfinal.cpu().contiguous())
                    sampled.append(y.detach().cpu().to(torch.int32))
            finally:
                for h in handles:h.remove()
            del ids,mask,pos,out,logits,probs,logp,scalar,xs,gs; torch.cuda.empty_cache()
            if st%max(rb*100,1)==0 or en==len(sel): print(json.dumps({'event':'fisher_score','mode':args.mode,'model':model_tag,'task':task,'completed':en,'total':len(sel)}),flush=True)
        scores={layer:torch.cat(parts[layer],0).contiguous() for layer in layers}; samp=torch.cat(sampled,0)
        sp=root/'scores'/f'{task}.pt'; save_torch(sp,{'format':'open_vocab_fisher_scores_v1','mode':args.mode,'model_tag':model_tag,'task':task,'row_ids':row_ids,'analysis_folds':sfolds,'sampled_token_id':samp,'scores':scores,'mc_samples_per_row':1})
        score_payload[task]={'row_ids':row_ids,'folds':sfolds,'scores':scores}
        task_manifest[task]={'rows':len(row_ids),'scores_path':str(sp),'scores_sha256':sha256_file(sp)}
        print('FISHER_SCORE_TASK_PASS=true',args.mode,model_tag,task,len(row_ids),flush=True)
      # Cross-fitted equal-task empirical Fisher eigenspaces. No centering: score covariance is a second moment.
      bases={'format':'open_vocab_empirical_fisher_basis_v1','mode':args.mode,'model_tag':model_tag,'layers':{}}
      rank_manifest={}
      for layer in layers:
        bases['layers'][str(layer)]={};rank_manifest[str(layer)]={}
        for fold in range(5):
            scaled=[]; counts={}
            for task in TASKS:
                obj=score_payload[task]; keep=[i for i,f in enumerate(obj['folds']) if int(f)!=fold]; x=obj['scores'][layer][keep].float().contiguous(); counts[task]=len(keep)
                if x.shape[0]<10: raise RuntimeError(f'too few Fisher fit rows {task} fold {fold}')
                scaled.append(x/math.sqrt(float(x.shape[0])))
            pooled=torch.cat(scaled,0).to(device=device,dtype=torch.float32)
            if not torch.isfinite(pooled).all(): raise RuntimeError(f'non-finite Fisher fit matrix {model_tag} layer={layer} fold={fold}')
            torch.manual_seed(SEED+900000+layer*100+fold); torch.cuda.manual_seed_all(SEED+900000+layer*100+fold)
            _u,s,vh=torch.linalg.svd(pooled,full_matrices=False)
            if not torch.isfinite(s).all(): raise RuntimeError(f'non-finite Fisher singular values {model_tag} layer={layer} fold={fold}')
            var=s.square(); total=var.sum()
            if not torch.isfinite(total) or float(total)<=0: raise RuntimeError(f'non-positive Fisher trace {model_tag} layer={layer} fold={fold}')
            cum=torch.cumsum(var,0)/total
            k=int(torch.searchsorted(cum,torch.tensor(0.95,device=device,dtype=cum.dtype)).item())+1; k=max(1,min(k,vh.shape[0]))
            B=vh[:k].T.detach().cpu().float().contiguous(); bases['layers'][str(layer)][str(fold)]={'basis':B,'fisher95_rank':k,'captured_trace_fraction':float(cum[k-1].detach().cpu()),'training_rows_by_task':counts}
            rank_manifest[str(layer)][str(fold)]={'fisher95_rank':k,'captured_trace_fraction':float(cum[k-1].detach().cpu())}
            print(json.dumps({'event':'fisher_basis','mode':args.mode,'model':model_tag,'layer':layer,'fold':fold,'rank':k}),flush=True)
            del pooled,_u,s,vh,var,cum,B; gc.collect();torch.cuda.empty_cache()
      bp=root/'fisher_bases.pt';save_torch(bp,bases)
    finally:
      del fp;gc.collect();torch.cuda.empty_cache()
    manifest={'status':'PASS','artifact_type':'open_vocab_empirical_fisher','mode':args.mode,'model_tag':model_tag,'definition':'one categorical score-gradient sample per row from FP predictive distribution; equal-task uncentered second moment; source-grouped 5-fold cross-fit; Fisher95','mc_samples_per_row':1,'score_storage_dtype':'float32','tasks':task_manifest,'ranks':rank_manifest,'basis_path':str(bp),'basis_sha256':sha256_file(bp),'mechanism_contract_sha256':sha256_file(MECH_CONTRACT),'worker_sha256':worker_sha,'code_manifest_sha256':code_sha,**prov,'sampling_seed_key':'fisher|model_tag|task|row_id','gpu':gpu_name(),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'slurm_array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID')}
    save_json(mp,manifest);print('FISHER_PASS=true',args.mode,model_tag)

if __name__=='__main__':main()
