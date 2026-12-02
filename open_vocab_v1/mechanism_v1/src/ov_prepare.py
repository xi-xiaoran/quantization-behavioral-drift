#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ov_common import *


def freeze_json(path,obj):
    if path.is_file():
        old=load_json(path)
        if old!=obj:
            raise RuntimeError(f'frozen JSON semantic drift: {path}')
    else:
        save_json(path,obj)

def main():
    # Immutable upstream gates.
    if sha256_file(DATASET_CONTRACT)!=DATASET_SHA:
        raise RuntimeError('dataset contract SHA drift')
    if sha256_file(O1_AUDIT)!=O1_AUDIT_SHA:
        raise RuntimeError('O1 audit SHA drift')
    o1=load_json(O1_AUDIT)
    if o1.get('status')!='PASS' or o1['observed'].get('manifests')!=30 or o1['observed'].get('task_artifacts')!=90:
        raise RuntimeError('O1 not zero-gap PASS')

    MECH.mkdir(parents=True,exist_ok=True)
    for d in ['protocol/folds','protocol/token_cache','registry','bases/full','bases/smoke','causal/full','causal/smoke','fisher/full','fisher/smoke','A/full','A/smoke','summaries/full','summaries/smoke','audits','logs','shared','slurm']:
        (MECH/d).mkdir(parents=True,exist_ok=True)

    dcontract=load_json(DATASET_CONTRACT)
    creg=load_json(COLLECTION_REGISTRY)
    source_reg=load_json(OV/'registry/source_formal_registry_v1.json')
    models={m['model_tag']:m for m in source_reg['models']}

    # Freeze the exact external runtime source used by later GPU workers. A
    # successful smoke may only be followed by full if these source files are
    # byte-identical; this closes a provenance gap not covered by the mechanism
    # code manifest itself.
    runtime_prov={}
    for qz,src in SOURCE_DIRS.items():
        runtime_prov[qz]={}
        for fn in ['cfv1_causal.py','cfv1_pipeline_common.py']:
            rp=src/fn
            if not rp.is_file(): raise RuntimeError(f'missing runtime source: {rp}')
            runtime_prov[qz][fn]={'path':str(rp),'sha256':sha256_file(rp),'bytes':rp.stat().st_size}
    runtime_payload={'status':'FROZEN','protocol_version':'open_vocab_mechanism_runtime_source_v1','quantizers':runtime_prov}
    freeze_json(RUNTIME_SOURCE_PROVENANCE,runtime_payload)

    # Re-audit all 90 O1 scientific collection artifacts against their own PASS
    # manifests before any mechanism fitting. This is deliberately performed
    # once in preparation (and again before full) instead of hashing the same
    # large files inside every GPU worker.
    integrity_targets={}
    expected_rows={'lambada':5153,'triviaqa':5000,'gsm8k':5264}
    for target_no,ent in enumerate(creg['targets'],1):
        tid=ent['target_id']; root=collection_root(tid); mp=root/'manifest.json'
        print(f'UPSTREAM_INTEGRITY {target_no}/30 {tid}',flush=True)
        if not mp.is_file(): raise RuntimeError(f'missing O1 manifest: {tid}')
        om=load_json(mp)
        if om.get('status')!='PASS' or om.get('target_id')!=tid:
            raise RuntimeError(f'non-PASS/mismatched O1 manifest: {tid}')
        if om.get('dataset_contract_sha256')!=DATASET_SHA or int(om.get('batch_size',-1))!=8:
            raise RuntimeError(f'O1 protocol drift: {tid}')
        tmeta={}
        for task,n in expected_rows.items():
            tm=om.get('tasks',{}).get(task)
            if not tm or int(tm.get('rows',-1))!=n or tm.get('batch_single_audit',{}).get('pred_match') is not True:
                raise RuntimeError(f'O1 task metadata drift: {tid} {task}')
            cp=root/task/'collection.pt'
            if not cp.is_file(): raise RuntimeError(f'missing O1 collection: {tid} {task}')
            actual=sha256_file(cp); expected=tm.get('collection_sha256')
            if actual!=expected: raise RuntimeError(f'O1 collection SHA drift: {tid} {task}')
            tmeta[task]={'path':str(cp),'sha256':actual,'bytes':cp.stat().st_size,'rows':n}
        integrity_targets[tid]={'manifest_path':str(mp),'manifest_sha256':sha256_file(mp),'tasks':tmeta}
    integrity_payload={'status':'FROZEN','protocol_version':'open_vocab_mechanism_upstream_collection_integrity_v1','dataset_contract_sha256':DATASET_SHA,'o1_audit_sha256':O1_AUDIT_SHA,'targets':integrity_targets,'counts':{'targets':len(integrity_targets),'task_artifacts':sum(len(x['tasks']) for x in integrity_targets.values())}}
    if integrity_payload['counts']!={'targets':30,'task_artifacts':90}: raise RuntimeError(f'upstream integrity count drift: {integrity_payload["counts"]}')
    freeze_json(UPSTREAM_COLLECTION_INTEGRITY,integrity_payload)

    upstream_provenance={
        'dataset_contract_sha256':DATASET_SHA,
        'o1_audit_sha256':O1_AUDIT_SHA,
        'collection_registry_sha256':sha256_file(COLLECTION_REGISTRY),
        'runtime_source_provenance_sha256':sha256_file(RUNTIME_SOURCE_PROVENANCE),
        'upstream_collection_integrity_sha256':sha256_file(UPSTREAM_COLLECTION_INTEGRITY),
    }

    # Mechanism folds are source-example grouped. This intentionally supersedes
    # O0 row-level fold IDs for downstream cross-fitting only; no collection is changed.
    fold_meta={}
    dataset_rows={}
    for task in TASKS:
        p=Path(dcontract['files'][task]['path'])
        if sha256_file(p)!=dcontract['files'][task]['sha256']:
            raise RuntimeError(f'dataset file SHA drift: {task}')
        rows=read_jsonl(p); dataset_rows[task]=rows
        frows=[]; counts=Counter(); src_folds={}
        for r in rows:
            f=analysis_fold(task,str(r['source_id']))
            old=src_folds.setdefault(str(r['source_id']),f)
            if old!=f: raise RuntimeError('source grouping failed')
            counts[f]+=1
            frows.append({'id':r['id'],'source_id':r['source_id'],'analysis_fold':f,'collection_fold':int(r['fold'])})
        if set(counts)!=set(range(5)): raise RuntimeError(f'missing mechanism fold: {task}')
        # GSM8K is the critical multi-position case: all four rows/problem must share a fold.
        if task=='gsm8k':
            by={};nby=Counter()
            for x in frows: by.setdefault(x['source_id'],set()).add(x['analysis_fold']);nby[x['source_id']]+=1
            bad=[k for k,v in by.items() if len(v)!=1]
            if bad: raise RuntimeError(f'GSM grouped-fold leakage: {bad[:5]}')
            badn=[(k,v) for k,v in nby.items() if int(v)!=4]
            if badn: raise RuntimeError(f'GSM source must have four positions: {badn[:5]}')
        elif len(src_folds)!=len(rows):
            raise RuntimeError(f'{task}: expected one decision row per source example')
        fp=fold_map_path(task); save_jsonl(fp,frows)
        changed=sum(int(x['analysis_fold'])!=int(x['collection_fold']) for x in frows)
        fold_meta[task]={'rows':len(rows),'source_examples':len(src_folds),'fold_counts':{str(k):int(v) for k,v in sorted(counts.items())},'collection_fold_mismatch_rows':int(changed),'path':str(fp),'sha256':sha256_file(fp)}
        print('FOLD_MAP',task,fold_meta[task],flush=True)

    # Token caches: exact prefixes already frozen by O0 target positions; one cache/model/task.
    token_cache_meta={}
    for model_tag,m in models.items():
        token_cache_meta[model_tag]={}
        tok=AutoTokenizer.from_pretrained(m['fp_snapshot'],local_files_only=True,use_fast=True)
        if tok.pad_token_id is None:
            if tok.eos_token_id is None: raise RuntimeError(f'{model_tag}: no pad/eos')
            tok.pad_token=tok.eos_token
        for task,rows in dataset_rows.items():
            token_lists=[]; target_ids=[]; row_ids=[]
            for r in rows:
                info=r['model_tokens'][model_tag]
                ids=tok(r['full_text'],add_special_tokens=False).input_ids
                pos=int(info['target_token_position']); tid=int(info['target_token_id'])
                if pos<=0 or pos>=len(ids) or int(ids[pos])!=tid or pos!=int(info['context_token_count']):
                    raise RuntimeError(f'token drift {model_tag} {r["id"]}')
                token_lists.append([int(x) for x in ids[:pos]])
                target_ids.append(tid); row_ids.append(r['id'])
            payload={'format':'open_vocab_mechanism_token_cache_v1','model_tag':model_tag,'task':task,'row_ids':row_ids,'target_token_ids':torch.tensor(target_ids,dtype=torch.int32),'token_lists':token_lists,'pad_token_id':int(tok.pad_token_id)}
            cp=token_cache_path(model_tag,task)
            if cp.is_file():
                old=torch.load(cp,map_location='cpu',weights_only=False)
                if old['row_ids']!=payload['row_ids'] or old['token_lists']!=payload['token_lists'] or int(old['pad_token_id'])!=int(payload['pad_token_id']) or not torch.equal(old['target_token_ids'],payload['target_token_ids']):
                    raise RuntimeError(f'existing token cache semantic drift: {model_tag} {task}')
            else:
                save_torch(cp,payload)
            token_cache_meta[model_tag][task]={'path':str(cp),'sha256':sha256_file(cp),'rows':len(row_ids),'pad_token_id':int(tok.pad_token_id)}
            print('TOKEN_CACHE',model_tag,task,len(row_ids),token_cache_meta[model_tag][task]['sha256'],flush=True)

    # Basis targets: exactly the 5 FP + 25 Q fresh O1 collection targets.
    basis_targets=[]
    for x in creg['targets']:
        y=dict(x); y['basis_index']=len(basis_targets); basis_targets.append(y)

    # Causal cells: 25 quantized conditions x three selected depths = 75.
    qtargets=[x for x in creg['targets'] if x['side']=='q']
    cells=[]
    for q in qtargets:
        for depth_index,layer in enumerate(q['selected_layers']):
            cells.append({'cell_index':len(cells),'condition_id':q['condition_id'],'quantizer':q['quantizer'],'model_tag':q['model_tag'],'q_target_id':q['target_id'],'fp_target_id':paired_fp_target(q['model_tag']),'layer':int(layer),'depth_index':depth_index,'calibration_source':q.get('calibration_source','na')})
    if len(cells)!=75: raise RuntimeError(len(cells))

    model_list=[]
    for i,m in enumerate(source_reg['models']):
        rep=next(x for x in qtargets if x['quantizer']=='gptq' and x['model_tag']==m['model_tag'] and x.get('calibration_source')=='c4_v1')
        model_list.append({'model_index':i,'model_tag':m['model_tag'],'selected_layers':[int(x) for x in m['selected_layers']],'fp_snapshot':m['fp_snapshot'],'gptq_anchor_condition_id':rep['condition_id']})

    # Comprehensive pre-full smoke: cover all five model families and every
    # quantizer runtime, including the previously fragile AWQ+SentencePiece and
    # AWQ-Qwen14 numerical path. This is intentionally broader than a single
    # condition so a successful smoke is a meaningful engineering gate for the
    # one-shot full DAG.
    smoke_specs=[
        ('qwen25_7b_instruct','gptq','c4_v1'),
        ('qwen25_14b_instruct','awq','wikitext_v1'),
        ('llama31_8b_instruct','gptq','c4_v1'),
        ('mistral7b_instruct_v03','awq','c4_v1'),
        ('mistral_nemo_instruct_2407','rtn','na'),
    ]
    smoke_q=[]
    for model_tag,qz,cal in smoke_specs:
        hits=[x for x in basis_targets if x['side']=='q' and x['model_tag']==model_tag and x['quantizer']==qz and x.get('calibration_source')==cal]
        if len(hits)!=1: raise RuntimeError(f'smoke target mismatch {(model_tag,qz,cal)} n={len(hits)}')
        smoke_q.append(hits[0])
    smoke_condition_ids=[x['condition_id'] for x in smoke_q]
    smoke_cells=[x for x in cells if x['condition_id'] in set(smoke_condition_ids)]
    if len(smoke_cells)!=15 or any(sum(int(c['condition_id']==cid) for c in smoke_cells)!=3 for cid in smoke_condition_ids):
        raise RuntimeError('comprehensive smoke must contain five conditions x three depths')
    smoke_models=[next(x for x in model_list if x['model_tag']==q['model_tag']) for q in smoke_q]
    smoke_basis=[]
    for q in smoke_q:
        fp=next(x for x in basis_targets if x['target_id']==paired_fp_target(q['model_tag']))
        smoke_basis.extend([fp['basis_index'],q['basis_index']])
    smoke_basis=sorted(set(smoke_basis))
    if len(smoke_basis)!=10: raise RuntimeError(f'expected 10 comprehensive-smoke basis targets, got {smoke_basis}')
    smoke_model_indices=sorted(set(x['model_index'] for x in smoke_models))
    if len(smoke_model_indices)!=5: raise RuntimeError(f'expected all five Fisher models in smoke, got {smoke_model_indices}')

    registry={
        'status':'FROZEN','protocol_version':'open_vocab_mechanism_v1_registry_v1',
        'upstream':upstream_provenance,
        'tasks':list(TASKS),'fold_maps':fold_meta,'token_caches':token_cache_meta,'basis_targets':basis_targets,'cells':cells,'models':model_list,
        'counts':{'basis_targets':30,'cells':75,'models':5},
        'smoke':{'profile':'comprehensive_all_5_models_all_3_quantizer_runtimes','basis_indices':smoke_basis,'cell_indices':[x['cell_index'] for x in smoke_cells],'model_indices':smoke_model_indices,'condition_ids':smoke_condition_ids,'conditions':[{'model_tag':q['model_tag'],'quantizer':q['quantizer'],'calibration_source':q.get('calibration_source'),'condition_id':q['condition_id']} for q in smoke_q]}
    }
    freeze_json(MECH_REGISTRY,registry)

    contract={
        'status':'FROZEN','protocol_version':'open_vocab_mechanism_v1_contract_v1','seed':SEED,
        'upstream':registry['upstream'],
        'analysis_folds':{'n_folds':5,'group_key':'dataset + source_id','reason':'prevent within-source leakage for multiple teacher-forced positions, especially four GSM8K positions/problem'},
        'shared_basis':{'tasks':list(TASKS),'equal_task_covariance':True,'per_task_centering':True,'rho':0.95,'tau_k':0.10,'m_shared':3,'primary_max_shared_dim':'uncapped','companion_cap':48,'no_padding':True,'svd':'exact torch.linalg.svd float32 CUDA'},
        'E1':{'behavior':'full-vocabulary top1','metrics':['top1_accuracy','flip_rate','NLL','entropy','top1_top2_margin']},
        'E2':{'overlap':'frobenius projector overlap / min(rank)','strong_damage':'G>0.10 AND max_samefold_cross < pooled_within_25th_percentile'},
        'E3_E4':{'main_methods':['shared','complement','qshared','random11','random23','random47','full_residual'],'engineering_zero_patch':'true no-hook replay; required to exactly reproduce O1 top-1 baseline before any nonzero residual intervention','all_rows':True,'stable_harm':True},
        'E5':{'rank_grid':list(RANK_GRID),'random_ranks':list(RAND_RANKS),'random_seeds':list(WITHIN_SHARED_RANDOM_SEEDS),'denominator':'full uncapped shared basis effect','natural_flips_only':True,'filtered_batch_zero_patch_gate':True},
        'E6':{'ranks':list(NEC_RANKS),'random_seeds':list(WITHIN_SHARED_RANDOM_SEEDS),'natural_flips_only':True,'filtered_batch_zero_patch_gate':True},
        'B':{'matched_control':'same rho/tau/m_shared with max_shared_dim=48','rank_grid':list(CAP48_RANK_GRID),'natural_flips_only':True,'filtered_batch_zero_patch_gate':True},
        'A':{'geometry':'FP Monte-Carlo empirical Fisher score-gradient covariance, equal-task, source-grouped 5-fold cross-fit','mc_samples_per_row':1,'score_storage_dtype':'float32','mc_seed_key':'fisher|model_tag|task|row_id','fisher_trace_rho':0.95,'fixed_ranks':[16,32,64],'fixed_rank_availability':'available iff every cross-fit fold has rank >= r; unavailable methods are omitted and summarized as NA','methods':['quant_core_r16','quant_core_r32','fisher_r16','fisher_r16_normmatch_core16','fisher_r32','fisher_r32_normmatch_core32','fisher_r64','fisher95','quant_core_r16_minus_fisher95','quant_core_r16_minus_fisher95_normmatch','quant_core_r32_minus_fisher95','quant_core_r32_minus_fisher95_normmatch','full_residual'],'natural_flips_only':True,'zero_natural_flips':'NA, not failure','filtered_batch_zero_patch_gate':True},
        'statistics':{'task_weighting':'equal','gptq_awq_calibration':'average within model','model_level_n':5,'bootstrap_replicates':5000,'bootstrap_seed':4242,'depth_permutations':100000,'depth_permutation_unit':'model after equal-task and within-model calibration averaging','permutation_plus_one':True,'LOTO_tasks':3,'LOTO_definition':'leave-one-task-out aggregation using the same frozen three-task basis; not a basis refit','zero_flips':'NA'},
        'execution':{'causal_row_batch':8,'causal_method_batch':1,'A_row_batch':8,'A_method_batch':1,'fisher_row_batch':4,'formal_collection_batch_size':8,'patch_batch_policy':'selected rows are replayed inside original contiguous O1 source-order batch blocks of 8; all-zero methods run with no hook; nonzero methods mutate only active residual positions in place; zero companion rows are not written; method_batch=1; exact no-hook replay top1 identity to O1 is a hard gate','gpu':'H200','max_concurrency':2},
        'smoke':{'basis_rows_per_fold_per_task':40,'fisher_rows_per_fold_per_task':8,'causal_max_flips_per_task':16,'causal_max_stable_per_task':16}
    }
    freeze_json(MECH_CONTRACT,contract)

    # Freeze the exact mechanism implementation before any GPU artifact is created.
    # This prevents a later full run from silently using code different from smoke.
    code_files=[]
    for pat in ['src/*.py','slurm/*.sbatch','submit_*.sh','check_*.sh','README.md','VERSION']:
        code_files.extend(sorted(MECH.glob(pat)))
    code_payload={
        'status':'FROZEN',
        'protocol_version':'open_vocab_mechanism_v1_code_manifest_v1',
        'files':{str(x.relative_to(MECH)):{'sha256':sha256_file(x),'bytes':x.stat().st_size} for x in code_files},
    }
    freeze_json(CODE_MANIFEST,code_payload)

    print('MECHANISM_PREPARE_PASS=true')
    print('MECHANISM_REGISTRY_SHA256=',sha256_file(MECH_REGISTRY))
    print('MECHANISM_CONTRACT_SHA256=',sha256_file(MECH_CONTRACT))
    print('CODE_MANIFEST_SHA256=',sha256_file(CODE_MANIFEST))
    print('SMOKE=',registry['smoke'])

if __name__=='__main__': main()
