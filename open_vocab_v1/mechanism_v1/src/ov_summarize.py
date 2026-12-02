#!/usr/bin/env python3
from __future__ import annotations

import argparse,csv,json,math,os,re,tarfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from ov_common import *


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=[]
    for r in rows:
        for k in r:
            if k not in keys:keys.append(k)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def causal_rates(fp,q,qp,fp_patch):
    flips=fp!=q;stable=~flips;qr=qp==fp;ind=fp_patch==q
    return {'natural_flips':int(flips.sum()),'q_rescue':rate(qr[flips]),'fp_induce':rate(ind[flips]),'joint':rate((qr&ind)[flips]),'q_harm':rate((qp!=q)[stable]),'fp_harm':rate((fp_patch!=fp)[stable])}


def flip_rates(fp,q,qp,fp_patch):
    qr=qp==fp;ind=fp_patch==q
    return {'q_rescue':rate(qr),'fp_induce':rate(ind),'joint':rate(qr&ind)}


def load_causal(mode,cell,task,kind='causal'):
    base=(MECH/kind/mode/cell['quantizer']/cell['condition_id']/f"layer_{cell['layer']}"/task/'causal.pt')
    return torch.load(base,map_location='cpu',weights_only=False)


def within_overlaps(b):
    vals=[]
    for i in range(5):
        for j in range(i+1,5):vals.append(projector_overlap(b[i],b[j]))
    return vals


def hierarchical(rows,metric,method=None,depth=None,qz=None,tasks=None,condition_ids=None):
    allowed=None if condition_ids is None else set(condition_ids)
    xs=[r for r in rows if (method is None or r.get('method')==method) and (depth is None or int(r.get('depth_index',-1))==depth) and (qz is None or r.get('quantizer')==qz) and (tasks is None or r.get('task') in tasks) and (allowed is None or r.get('condition_id') in allowed) and r.get(metric) is not None]
    # Equal task within condition/depth/method, then calibration variants
    # within model, then model-level mean. Model values are the inferential units.
    c=defaultdict(list)
    for r in xs:c[(r['quantizer'],r['model_tag'],r['condition_id'],r.get('calibration_source','na'))].append(float(r[metric]))
    cm={k:float(np.mean(v)) for k,v in c.items()}
    m=defaultdict(list)
    for (q,mname,cid,cal),v in cm.items():m[(q,mname)].append(v)
    mv={k:float(np.mean(v)) for k,v in m.items()}
    byq=defaultdict(dict)
    for (q,mname),v in mv.items():byq[q][mname]=v
    out={}
    for q,mm in byq.items():
        names=sorted(mm);vals=[float(mm[n]) for n in names]
        out[q]={'mean':float(np.mean(vals)),'model_values':vals,'model_names':names,'model_map':{n:float(mm[n]) for n in names}}
    return out


def bootstrap(vals,n=5000,seed=4242):
    vals=np.asarray(vals,dtype=float)
    if vals.size==0:return None
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(vals),size=(n,len(vals))); z=vals[idx].mean(1)
    return [float(np.percentile(z,2.5)),float(np.percentile(z,97.5))]


def model_stat(rows,metric,method,depth,qz,tasks=None,condition_ids=None,seed=4242):
    h=hierarchical(rows,metric,method=method,depth=depth,qz=qz,tasks=tasks,condition_ids=condition_ids).get(qz)
    if not h:return {'mean':None,'ci95':None,'n_models':0,'model_map':{}}
    return {'mean':h['mean'],'ci95':bootstrap(h['model_values'],seed=seed),'n_models':len(h['model_values']),'model_map':h['model_map']}


def paired_model_difference(a,b,seed=4242):
    am=a.get('model_map',{});bm=b.get('model_map',{});names=sorted(set(am)&set(bm))
    if not names:return {'mean':None,'ci95':None,'n_models':0,'model_values':{}}
    vals=[float(am[n]-bm[n]) for n in names]
    return {'mean':float(np.mean(vals)),'ci95':bootstrap(vals,seed=seed),'n_models':len(vals),'model_values':{n:v for n,v in zip(names,vals)}}


def average_model_stats(stats):
    maps=[x.get('model_map',{}) for x in stats if x]
    if not maps:return {'mean':None,'ci95':None,'n_models':0,'model_map':{}}
    names=sorted(set.intersection(*(set(m) for m in maps))) if maps else []
    mm={n:float(np.mean([m[n] for m in maps])) for n in names}
    vals=[mm[n] for n in names]
    return {'mean':None if not vals else float(np.mean(vals)),'ci95':None if not vals else bootstrap(vals,seed=SEED+909),'n_models':len(vals),'model_map':mm}


def rankdata(x):
    x=np.asarray(x,float);order=np.argsort(x,kind='mergesort');r=np.empty(len(x),float);i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:j+=1
        r[order[i:j]]=(i+j-1)/2+1;i=j
    return r


def spear3(y):
    x=np.array([1.,2.,3.]);ry=rankdata(y)
    if np.std(ry)==0:return 0.0
    return float(np.corrcoef(x,ry)[0,1])


def depth_perm(main_rows,qz,metric='q_rescue',method='shared',R=100000):
    # Model-blocked depth permutation. First average tasks within each
    # condition, then GPTQ/AWQ calibration variants within model. The
    # independent permutation unit is therefore one three-depth curve/model.
    cond_depth=defaultdict(list)
    for r in main_rows:
        if r['quantizer']==qz and (method is None or r.get('method')==method) and r.get(metric) is not None:
            cond_depth[(r['model_tag'],r['condition_id'],int(r['depth_index']))].append(float(r[metric]))
    model_depth=defaultdict(list)
    for (model,cid,depth),vals in cond_depth.items():
        model_depth[(model,depth)].append(float(np.mean(vals)))  # equal task within condition
    curves={}
    for (model,depth),vals in model_depth.items():
        curves.setdefault(model,{})[depth]=float(np.mean(vals))  # calibration avg within model
    ys=[np.array([d[i] for i in range(3)],float) for d in curves.values() if set(d)=={0,1,2}]
    if not ys:return None
    obs=float(np.mean([spear3(y) for y in ys]));perms=np.asarray([[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]])
    table=np.asarray([[spear3(y[p]) for p in perms] for y in ys])
    rng=np.random.default_rng(SEED+700)
    ge=0;done=0
    for st in range(0,R,5000):
        n=min(5000,R-st);ch=rng.integers(0,6,size=(n,len(ys)));vals=np.empty((n,len(ys)))
        for b in range(len(ys)):vals[:,b]=table[b,ch[:,b]]
        z=vals.mean(1);ge+=int((z>=obs-1e-12).sum());done+=n
    return {'models':len(ys),'mean_spearman':obs,'one_sided_positive_p':(ge+1)/(done+1),'samples':done,'plus_one':True,'unit':'model after equal-task and calibration averaging'}


def effective_rank(method_vals,denom,thr):
    if denom is None or denom<=0:return None
    pairs=[]
    for name,v in method_vals.items():
        m=re.fullmatch(r'prefix_r(\d+)',name)
        if m and v is not None:pairs.append((int(m.group(1)),float(v)))
    for r,v in sorted(pairs):
        if v>=thr*denom:return r
    return 'FULL_ONLY'


def summarize(mode):
    reg=mechanism_registry(); contract=mechanism_contract(); out=MECH/'summaries'/mode;out.mkdir(parents=True,exist_ok=True)

    # Revalidate frozen external runtime sources and all 90 upstream O1
    # collection artifacts at the terminal audit boundary as well. This catches
    # any drift that could have occurred after submission but before summary.
    rp=load_json(RUNTIME_SOURCE_PROVENANCE)
    for qz,files in rp['quantizers'].items():
        for fn,meta in files.items():
            pp=Path(meta['path'])
            if not pp.is_file() or sha256_file(pp)!=meta['sha256']:
                raise RuntimeError(f'runtime source drift before summary: {qz} {fn}')
    ui=load_json(UPSTREAM_COLLECTION_INTEGRITY)
    if ui.get('status')!='FROZEN' or ui.get('counts')!={'targets':30,'task_artifacts':90}:
        raise RuntimeError('upstream collection integrity manifest invalid')
    for tid,tmeta in ui['targets'].items():
        mp=Path(tmeta['manifest_path'])
        if not mp.is_file() or sha256_file(mp)!=tmeta['manifest_sha256']:
            raise RuntimeError(f'O1 manifest drift before summary: {tid}')
        for task,meta in tmeta['tasks'].items():
            cp=Path(meta['path'])
            if not cp.is_file() or sha256_file(cp)!=meta['sha256']:
                raise RuntimeError(f'O1 collection drift before summary: {tid} {task}')
    if mode=='smoke':
        basis_indices=[int(i) for i in reg['smoke']['basis_indices']];cells=[reg['cells'][int(i)] for i in reg['smoke']['cell_indices']];models=[reg['models'][int(i)] for i in reg['smoke']['model_indices']]
    else:
        basis_indices=list(range(30));cells=reg['cells'];models=reg['models']
    errors=[]
    # zero-gap prerequisites
    for i in basis_indices:
        tid=reg['basis_targets'][i]['target_id'];root=MECH/'bases'/mode/tid;p=root/'manifest.json'
        if not p.is_file() or not (root/'bases.pt').is_file():errors.append(f'BASIS {tid}')
        else:
            bm=load_json(p)
            if bm.get('status')!='PASS' or bm.get('code_manifest_sha256')!=code_manifest_sha() or bm.get('mechanism_contract_sha256')!=sha256_file(MECH_CONTRACT) or bm.get('runtime_source_provenance_sha256')!=sha256_file(RUNTIME_SOURCE_PROVENANCE) or bm.get('upstream_collection_integrity_sha256')!=sha256_file(UPSTREAM_COLLECTION_INTEGRITY):errors.append(f'BASIS_META {tid}')
            if bm.get('basis_sha256')!=sha256_file(root/'bases.pt'):errors.append(f'BASIS_SHA {tid}')
            bb=torch.load(root/'bases.pt',map_location='cpu',weights_only=False)
            layers=reg['basis_targets'][i]['selected_layers']
            for layer in layers:
                if str(layer) not in bb.get('layers',{}) or set(bb['layers'][str(layer)].keys())!=set(map(str,range(5))):errors.append(f'BASIS_FOLDS {tid} {layer}')
    for c in cells:
        for kind in ['causal','A']:
            root=MECH/kind/mode/c['quantizer']/c['condition_id']/f"layer_{c['layer']}";p=root/'manifest.json'
            if not p.is_file():errors.append(f'{kind} {c["condition_id"]} {c["layer"]}')
            else:
                mm=load_json(p)
                if mm.get('status')!='PASS' or mm.get('code_manifest_sha256')!=code_manifest_sha() or mm.get('mechanism_contract_sha256')!=sha256_file(MECH_CONTRACT) or mm.get('runtime_source_provenance_sha256')!=sha256_file(RUNTIME_SOURCE_PROVENANCE) or mm.get('upstream_collection_integrity_sha256')!=sha256_file(UPSTREAM_COLLECTION_INTEGRITY):errors.append(f'{kind}_META {c["condition_id"]} {c["layer"]}')
                if set(mm.get('tasks',{}))!=set(TASKS):errors.append(f'{kind}_TASKSET {c["condition_id"]} {c["layer"]}')
                for task in TASKS:
                    cp=root/task/'causal.pt'
                    if not cp.is_file():errors.append(f'{kind}_FILE {c["condition_id"]} {c["layer"]} {task}')
                    elif mm.get('tasks',{}).get(task,{}).get('sha256')!=sha256_file(cp):errors.append(f'{kind}_SHA {c["condition_id"]} {c["layer"]} {task}')
    for m in models:
        root=MECH/'fisher'/mode/m['model_tag'];p=root/'manifest.json'
        if not p.is_file() or not (root/'fisher_bases.pt').is_file():errors.append(f'FISHER {m["model_tag"]}')
        else:
            mm=load_json(p)
            if mm.get('status')!='PASS' or mm.get('code_manifest_sha256')!=code_manifest_sha() or mm.get('mechanism_contract_sha256')!=sha256_file(MECH_CONTRACT) or mm.get('runtime_source_provenance_sha256')!=sha256_file(RUNTIME_SOURCE_PROVENANCE) or mm.get('upstream_collection_integrity_sha256')!=sha256_file(UPSTREAM_COLLECTION_INTEGRITY):errors.append(f'FISHER_META {m["model_tag"]}')
            if mm.get('basis_sha256')!=sha256_file(root/'fisher_bases.pt'):errors.append(f'FISHER_BASIS_SHA {m["model_tag"]}')
            if set(mm.get('tasks',{}))!=set(TASKS):errors.append(f'FISHER_TASKSET {m["model_tag"]}')
            for task in TASKS:
                sp=root/'scores'/f'{task}.pt'
                if not sp.is_file():errors.append(f'FISHER_SCORE {m["model_tag"]} {task}')
                elif mm.get('tasks',{}).get(task,{}).get('scores_sha256')!=sha256_file(sp):errors.append(f'FISHER_SCORE_SHA {m["model_tag"]} {task}')
    if errors:raise RuntimeError('zero-gap prerequisite failure: '+ '; '.join(errors[:20]))

    qconditions=[]
    if mode=='smoke':
        wanted=set(reg['smoke']['condition_ids']);qconditions=[x for x in reg['basis_targets'] if x['side']=='q' and x['condition_id'] in wanted]
    else:qconditions=[x for x in reg['basis_targets'] if x['side']=='q']
    cell_lookup={(c['condition_id'],int(c['layer'])):c for c in reg['cells']}

    # E1
    e1=[]
    for qent in qconditions:
        fp_tid=paired_fp_target(qent['model_tag']);qtid=qent['target_id']
        for task in TASKS:
            f=load_collection(fp_tid,task);q=load_collection(qtid,task)
            if f['row_ids']!=q['row_ids']:raise RuntimeError(f'E1 row mismatch {qent["condition_id"]} {task}')
            fb=f['behavior'];qb=q['behavior']
            if not torch.equal(fb['target_token_id'],qb['target_token_id']):raise RuntimeError(f'E1 target mismatch {qent["condition_id"]} {task}')
            fp=fb['pred_token_id'].numpy();qp=qb['pred_token_id'].numpy();gold=fb['target_token_id'].numpy()
            e1.append({'quantizer':qent['quantizer'],'condition_id':qent['condition_id'],'model_tag':qent['model_tag'],'calibration_source':qent.get('calibration_source','na'),'task':task,'rows':len(fp),'fp_acc':float((fp==gold).mean()),'q_acc':float((qp==gold).mean()),'acc_gap_pp':100*float((qp==gold).mean()-(fp==gold).mean()),'flip_rate':float((fp!=qp).mean()),'fp_nll':float(fb['nll'].float().mean()),'q_nll':float(qb['nll'].float().mean()),'nll_gap':float(qb['nll'].float().mean()-fb['nll'].float().mean()),'entropy_gap':float(qb['entropy'].float().mean()-fb['entropy'].float().mean()),'margin_gap':float(qb['margin'].float().mean()-fb['margin'].float().mean())})
    write_csv(out/'E1_behavior.csv',e1)

    # E2 basis geometry
    e2=[]; fp_basis_cache={}
    for qent in qconditions:
        fp_tid=paired_fp_target(qent['model_tag'])
        if fp_tid not in fp_basis_cache:
            fp_basis_cache[fp_tid]=torch.load(MECH/'bases'/mode/fp_tid/'bases.pt',map_location='cpu',weights_only=False)
        fbase=fp_basis_cache[fp_tid];qbase=torch.load(MECH/'bases'/mode/qent['target_id']/'bases.pt',map_location='cpu',weights_only=False)
        for di,layer in enumerate(qent['selected_layers']):
            F=[fbase['layers'][str(layer)][str(f)]['uncapped']['basis'] for f in range(5)];Q=[qbase['layers'][str(layer)][str(f)]['uncapped']['basis'] for f in range(5)];fw=within_overlaps(F);qw=within_overlaps(Q);cross=[projector_overlap(F[f],Q[f]) for f in range(5)];G=min(float(np.median(fw)),float(np.median(qw)))-float(np.median(cross));p25=float(np.percentile(np.asarray(fw+qw),25));strong=bool(G>0.10 and max(cross)<p25)
            rel_damage=[]
            for task in TASKS:
                fc=load_collection(fp_tid,task);qc=load_collection(qent['target_id'],task);fs=fc['states'][layer].float();qs=qc['states'][layer].float();rel_damage.append(float(((fs-qs).norm(dim=1)/fs.norm(dim=1).clamp_min(1e-12)).mean()))
            e2.append({'quantizer':qent['quantizer'],'condition_id':qent['condition_id'],'model_tag':qent['model_tag'],'calibration_source':qent.get('calibration_source','na'),'depth_index':di,'layer':layer,'fp_within_median':float(np.median(fw)),'q_within_median':float(np.median(qw)),'cross_median':float(np.median(cross)),'cross_max':float(max(cross)),'pooled_within_p25':p25,'gap_G':G,'strong_damage':strong,'relative_residual_norm_macro':float(np.mean(rel_damage)),'fp_rank_mean':float(np.mean([x.shape[1] for x in F])),'q_rank_mean':float(np.mean([x.shape[1] for x in Q])),'fp_cap48_rank_mean':float(np.mean([fbase['layers'][str(layer)][str(f)]['cap48']['shared_k'] for f in range(5)])),'q_cap48_rank_mean':float(np.mean([qbase['layers'][str(layer)][str(f)]['cap48']['shared_k'] for f in range(5)]))})
    write_csv(out/'E2_geometry.csv',e2)

    # A geometry is summarized independently of which rows happen to flip.
    # This avoids weighting shared/Fisher overlap by the behavioral flip distribution.
    A_geometry=[]
    shared_cache=fp_basis_cache; fisher_cache={}
    for c in cells:
        sk=(c['fp_target_id'],mode); fk=(c['model_tag'],mode)
        if sk not in shared_cache: shared_cache[sk]=torch.load(MECH/'bases'/mode/c['fp_target_id']/'bases.pt',map_location='cpu',weights_only=False)
        if fk not in fisher_cache: fisher_cache[fk]=torch.load(MECH/'fisher'/mode/c['model_tag']/'fisher_bases.pt',map_location='cpu',weights_only=False)
        sb=shared_cache[sk]; fb=fisher_cache[fk]; layer=int(c['layer'])
        for fold in range(5):
            B=sb['layers'][str(layer)][str(fold)]['uncapped']['basis'].float(); F=fb['layers'][str(layer)][str(fold)]['basis'].float()
            d=int(B.shape[0]); sr=int(B.shape[1]); fr=int(F.shape[1]); ov=projector_overlap(B,F); chance=float(max(sr,fr)/d); adjusted=None if chance>=1.0-1e-12 else float((ov-chance)/(1.0-chance))
            row={'quantizer':c['quantizer'],'condition_id':c['condition_id'],'model_tag':c['model_tag'],'calibration_source':c.get('calibration_source','na'),'depth_index':c['depth_index'],'layer':layer,'fold':fold,'hidden_dim':d,'shared_rank':sr,'shared_rank_fraction':float(sr/d),'fisher95_rank':fr,'fisher95_rank_fraction':float(fr/d),'shared_fisher95_overlap':ov,'shared_fisher95_overlap_random_expectation':chance,'shared_fisher95_overlap_excess':float(ov-chance),'shared_fisher95_overlap_chance_adjusted':adjusted}
            if B.shape[1]>=16:
                ov16=projector_overlap(B[:,:16],F); ch16=float(max(16,fr)/d); row['core16_fisher95_overlap']=ov16; row['core16_fisher95_overlap_random_expectation']=ch16; row['core16_fisher95_overlap_excess']=float(ov16-ch16); row['core16_fisher95_overlap_chance_adjusted']=None if ch16>=1.0-1e-12 else float((ov16-ch16)/(1.0-ch16))
            if B.shape[1]>=32:
                ov32=projector_overlap(B[:,:32],F); ch32=float(max(32,fr)/d); row['core32_fisher95_overlap']=ov32; row['core32_fisher95_overlap_random_expectation']=ch32; row['core32_fisher95_overlap_excess']=float(ov32-ch32); row['core32_fisher95_overlap_chance_adjusted']=None if ch32>=1.0-1e-12 else float((ov32-ch32)/(1.0-ch32))
            A_geometry.append(row)
    write_csv(out/'A_geometry.csv',A_geometry)

    main_rows=[];e5_rows=[];e6_rows=[];B_rows=[];A_rows=[]
    for c in cells:
      for task in TASKS:
        p=load_causal(mode,c,task,'causal'); fpall=p['fp_pred'].numpy();qall=p['q_pred'].numpy();mi=p['main_row_indices'].numpy();fp=fpall[mi];q=qall[mi];qp=p['main_q_pred'].numpy();ff=p['main_fp_pred'].numpy()
        for j,name in enumerate(p['main_method_names']):main_rows.append({'quantizer':c['quantizer'],'condition_id':c['condition_id'],'model_tag':c['model_tag'],'calibration_source':c.get('calibration_source','na'),'depth_index':c['depth_index'],'layer':c['layer'],'task':task,'method':name,**causal_rates(fp,q,qp[:,j],ff[:,j])})
        fi=p['flip_row_indices'].numpy();fpf=fpall[fi];qf=qall[fi]
        for key,prefix,store in [('e5','',e5_rows),('e6','',e6_rows),('B','',B_rows)]:
            names=p[f'{key}_method_names'];qo=p[f'{key}_q_pred'].numpy();fo=p[f'{key}_fp_pred'].numpy()
            for j,name in enumerate(names):store.append({'quantizer':c['quantizer'],'condition_id':c['condition_id'],'model_tag':c['model_tag'],'calibration_source':c.get('calibration_source','na'),'depth_index':c['depth_index'],'layer':c['layer'],'task':task,'method':name,**flip_rates(fpf,qf,qo[:,j],fo[:,j])})
        a=load_causal(mode,c,task,'A');afi=a['flip_row_indices'].numpy();afp=a['fp_pred'].numpy()[afi];aq=a['q_pred'].numpy()[afi];aqp=a['q_patched_pred'].numpy();aff=a['fp_patched_pred'].numpy()
        for j,name in enumerate(a['method_names']):
            metas=a.get('patch_meta',[]);d={'quantizer':c['quantizer'],'condition_id':c['condition_id'],'model_tag':c['model_tag'],'calibration_source':c.get('calibration_source','na'),'depth_index':c['depth_index'],'layer':c['layer'],'task':task,'method':name,**flip_rates(afp,aq,aqp[:,j],aff[:,j])}
            if metas:
                for k in ['fisher95_rank','overlap_core16_fisher95','overlap_core32_fisher95','fisher95_projection_norm','delta_norm','core16_norm','core16_minus_fisher_norm','core32_norm','core32_minus_fisher_norm']:
                    vals=[m[k] for m in metas if k in m]
                    if vals:d['mean_'+k]=float(np.mean(vals))
                ratios=[m['fisher95_projection_norm']/m['delta_norm'] for m in metas if m.get('delta_norm',0)>0]
                if ratios:d['mean_fisher95_projection_over_delta_norm']=float(np.mean(ratios))
                for r in [16,32]:
                    rr=[m[f'core{r}_minus_fisher_norm']/m[f'core{r}_norm'] for m in metas if m.get(f'core{r}_norm',0)>0]
                    if rr:d[f'mean_core{r}_remaining_norm_fraction']=float(np.mean(rr))
            A_rows.append(d)
    for nm,rr in [('E3_E4_main.csv',main_rows),('E5_rank.csv',e5_rows),('E6_necessity.csv',e6_rows),('B_cap48.csv',B_rows),('A_fisher.csv',A_rows)]:write_csv(out/nm,rr)

    summary={'status':'PASS','mode':mode,'counts':{'E1_rows':len(e1),'E2_rows':len(e2),'main_rows':len(main_rows),'E5_rows':len(e5_rows),'E6_rows':len(e6_rows),'B_rows':len(B_rows),'A_rows':len(A_rows),'A_geometry_rows':len(A_geometry)},'headline':{}}
    if mode=='full':
        # E1 hierarchical
        summary['headline']['E1']={}
        for qz in ['gptq','awq','rtn']:
            x=hierarchical(e1,'flip_rate',qz=qz).get(qz);g=hierarchical(e1,'acc_gap_pp',qz=qz).get(qz)
            summary['headline']['E1'][qz]={'flip_rate':None if not x else x['mean'],'flip_rate_ci95':None if not x else bootstrap(x['model_values'],seed=SEED+1),'acc_gap_pp':None if not g else g['mean'],'acc_gap_ci95':None if not g else bootstrap(g['model_values'],seed=SEED+2)}
        # E2 strong counts and depth gap
        summary['headline']['E2']={}
        for qz in ['gptq','awq','rtn']:
            rr=[r for r in e2 if r['quantizer']==qz];summary['headline']['E2'][qz]={'strong':sum(bool(r['strong_damage']) for r in rr),'cells':len(rr),'positive_G':sum(r['gap_G']>0 for r in rr),'gap_by_depth':[hierarchical(e2,'gap_G',depth=d,qz=qz).get(qz,{}).get('mean') for d in range(3)],'depth_permutation_gap_G':depth_perm(e2,qz,'gap_G',None,100000)}
        # E3/E4 hierarchical curves
        summary['headline']['E3_E4']={}
        for qz in ['gptq','awq','rtn']:
            summary['headline']['E3_E4'][qz]={}
            for method in SCIENCE_MAIN_METHODS:
                summary['headline']['E3_E4'][qz][method]={m:[hierarchical(main_rows,m,method=method,depth=d,qz=qz).get(qz,{}).get('mean') for d in range(3)] for m in ['q_rescue','joint','q_harm']}
            summary['headline']['E3_E4'][qz]['depth_permutation_shared_q']=depth_perm(main_rows,qz,'q_rescue','shared',100000)
            summary['headline']['E3_E4'][qz]['depth_permutation_shared_joint']=depth_perm(main_rows,qz,'joint','shared',100000)
        # Compact final-depth structured-vs-generic contrasts.
        summary['headline']['E4_specificity_final']={}
        for qz in ['gptq','awq','rtn']:
            sq=hierarchical(main_rows,'q_rescue',method='shared',depth=2,qz=qz).get(qz,{}).get('mean'); sj=hierarchical(main_rows,'joint',method='shared',depth=2,qz=qz).get(qz,{}).get('mean')
            cq=hierarchical(main_rows,'q_rescue',method='complement',depth=2,qz=qz).get(qz,{}).get('mean'); cj=hierarchical(main_rows,'joint',method='complement',depth=2,qz=qz).get(qz,{}).get('mean')
            qq=hierarchical(main_rows,'q_rescue',method='qshared',depth=2,qz=qz).get(qz,{}).get('mean'); qj=hierarchical(main_rows,'joint',method='qshared',depth=2,qz=qz).get(qz,{}).get('mean')
            rq=[];rj=[]
            for seed in AMBIENT_RANDOM_SEEDS:
                x=hierarchical(main_rows,'q_rescue',method=f'random{seed}',depth=2,qz=qz).get(qz,{}).get('mean'); y=hierarchical(main_rows,'joint',method=f'random{seed}',depth=2,qz=qz).get(qz,{}).get('mean')
                if x is not None:rq.append(x)
                if y is not None:rj.append(y)
            summary['headline']['E4_specificity_final'][qz]={'shared_q':sq,'shared_joint':sj,'complement_q':cq,'complement_joint':cj,'qshared_q':qq,'qshared_joint':qj,'random_q_mean':None if not rq else float(np.mean(rq)),'random_joint_mean':None if not rj else float(np.mean(rj)),'shared_minus_complement_q':None if sq is None or cq is None else sq-cq,'shared_minus_complement_joint':None if sj is None or cj is None else sj-cj,'shared_minus_random_q':None if sq is None or not rq else sq-float(np.mean(rq)),'shared_minus_random_joint':None if sj is None or not rj else sj-float(np.mean(rj))}
        summary['headline']['E3_E4_final_inference']={}
        for qi,qz in enumerate(['gptq','awq','rtn']):
            sq=model_stat(main_rows,'q_rescue','shared',2,qz,seed=SEED+100+qi); sj=model_stat(main_rows,'joint','shared',2,qz,seed=SEED+110+qi)
            cq=model_stat(main_rows,'q_rescue','complement',2,qz,seed=SEED+120+qi); cj=model_stat(main_rows,'joint','complement',2,qz,seed=SEED+130+qi)
            qq=model_stat(main_rows,'q_rescue','qshared',2,qz,seed=SEED+140+qi); qj=model_stat(main_rows,'joint','qshared',2,qz,seed=SEED+150+qi)
            rqs=[model_stat(main_rows,'q_rescue',f'random{s}',2,qz,seed=SEED+160+qi+s) for s in AMBIENT_RANDOM_SEEDS]
            rjs=[model_stat(main_rows,'joint',f'random{s}',2,qz,seed=SEED+170+qi+s) for s in AMBIENT_RANDOM_SEEDS]
            rq=average_model_stats(rqs); rj=average_model_stats(rjs)
            summary['headline']['E3_E4_final_inference'][qz]={
                'shared_q':{k:sq[k] for k in ['mean','ci95','n_models']},'shared_joint':{k:sj[k] for k in ['mean','ci95','n_models']},
                'shared_minus_complement_q':paired_model_difference(sq,cq,SEED+180+qi),'shared_minus_complement_joint':paired_model_difference(sj,cj,SEED+190+qi),
                'shared_minus_random_q':paired_model_difference(sq,rq,SEED+200+qi),'shared_minus_random_joint':paired_model_difference(sj,rj,SEED+210+qi),
                'shared_minus_qshared_q':paired_model_difference(sq,qq,SEED+220+qi),'shared_minus_qshared_joint':paired_model_difference(sj,qj,SEED+230+qi),
            }
        # E5/B condition-level effective ranks at final depth.
        def eff_counts(rows,prefix_kind='uncapped'):
            res={}
            for qz in ['gptq','awq','rtn']:
                conds=defaultdict(lambda:defaultdict(list))
                for r in rows:
                    if r['quantizer']==qz and int(r['depth_index'])==2:
                        conds[r['condition_id']][r['method']].append(r)
                vals=[]
                for cid,methods in conds.items():
                    qmv={n:float(np.mean([x['q_rescue'] for x in xs if x['q_rescue'] is not None])) if any(x['q_rescue'] is not None for x in xs) else None for n,xs in methods.items()}
                    jmv={n:float(np.mean([x['joint'] for x in xs if x['joint'] is not None])) if any(x['joint'] is not None for x in xs) else None for n,xs in methods.items()}
                    if prefix_kind=='uncapped':
                        dq=qmv.get('full_shared');dj=jmv.get('full_shared');qmap=qmv;jmap=jmv
                    else:
                        dq=qmv.get('cap48_full_shared');dj=jmv.get('cap48_full_shared');qmap={n.replace('cap48_',''):v for n,v in qmv.items()};jmap={n.replace('cap48_',''):v for n,v in jmv.items()}
                    vals.append({'q80':effective_rank(qmap,dq,.8),'q90':effective_rank(qmap,dq,.9),'joint80':effective_rank(jmap,dj,.8),'joint90':effective_rank(jmap,dj,.9)})
                res[qz]={k:dict(Counter(v[k] if v[k] is not None else 'NA' for v in vals)) for k in ['q80','q90','joint80','joint90']}
            return res
        summary['headline']['E5_effective_rank_final']=eff_counts(e5_rows,'uncapped');summary['headline']['B_cap48_effective_rank_final']=eff_counts(B_rows,'cap48')
        summary['headline']['B_cap_sensitivity_final']={}
        for qi,qz in enumerate(['gptq','awq','rtn']):
            uq=model_stat(e5_rows,'q_rescue','full_shared',2,qz,seed=SEED+240+qi);uj=model_stat(e5_rows,'joint','full_shared',2,qz,seed=SEED+250+qi)
            cq=model_stat(B_rows,'q_rescue','cap48_full_shared',2,qz,seed=SEED+260+qi);cj=model_stat(B_rows,'joint','cap48_full_shared',2,qz,seed=SEED+270+qi)
            summary['headline']['B_cap_sensitivity_final'][qz]={'uncapped_q':{k:uq[k] for k in ['mean','ci95','n_models']},'cap48_q':{k:cq[k] for k in ['mean','ci95','n_models']},'cap48_minus_uncapped_q':paired_model_difference(cq,uq,SEED+280+qi),'uncapped_joint':{k:uj[k] for k in ['mean','ci95','n_models']},'cap48_joint':{k:cj[k] for k in ['mean','ci95','n_models']},'cap48_minus_uncapped_joint':paired_model_difference(cj,uj,SEED+290+qi)}
        summary['headline']['E5_ordered_minus_random_final']={}
        for qi,qz in enumerate(['gptq','awq','rtn']):
            summary['headline']['E5_ordered_minus_random_final'][qz]={}
            for r in RAND_RANKS:
                pq=model_stat(e5_rows,'q_rescue',f'prefix_r{r}',2,qz,seed=SEED+300+qi+r); pj=model_stat(e5_rows,'joint',f'prefix_r{r}',2,qz,seed=SEED+330+qi+r)
                rqs=[model_stat(e5_rows,'q_rescue',f'rand{seed}_r{r}',2,qz,seed=SEED+360+qi+r+seed) for seed in WITHIN_SHARED_RANDOM_SEEDS]
                rjs=[model_stat(e5_rows,'joint',f'rand{seed}_r{r}',2,qz,seed=SEED+390+qi+r+seed) for seed in WITHIN_SHARED_RANDOM_SEEDS]
                rq=average_model_stats(rqs);rj=average_model_stats(rjs)
                summary['headline']['E5_ordered_minus_random_final'][qz][str(r)]={'q':paired_model_difference(pq,rq,SEED+420+qi+r),'joint':paired_model_difference(pj,rj,SEED+450+qi+r),'ordered_q':{k:pq[k] for k in ['mean','ci95','n_models']},'ordered_joint':{k:pj[k] for k in ['mean','ci95','n_models']},'random_q_mean':{k:rq[k] for k in ['mean','ci95','n_models']},'random_joint_mean':{k:rj[k] for k in ['mean','ci95','n_models']}}
        # E6 final: paired model-level necessity/specificity.
        summary['headline']['E6_final']={}
        for qi,qz in enumerate(['gptq','awq','rtn']):
            qzout={}
            for r in NEC_RANKS:
                # Every E6 contrast is condition-matched. If a rank is unavailable
                # for one calibration condition, the full-residual reference is
                # restricted to the exact same available condition set.
                avail={x['condition_id'] for x in e6_rows if x['quantizer']==qz and int(x['depth_index'])==2 and x['method']==f'remainder_r{r}'}
                fullq=model_stat(main_rows,'q_rescue','full_residual',2,qz,condition_ids=avail,seed=SEED+500+qi+r);fullj=model_stat(main_rows,'joint','full_residual',2,qz,condition_ids=avail,seed=SEED+510+qi+r)
                remq=model_stat(e6_rows,'q_rescue',f'remainder_r{r}',2,qz,condition_ids=avail,seed=SEED+520+qi+r);remj=model_stat(e6_rows,'joint',f'remainder_r{r}',2,qz,condition_ids=avail,seed=SEED+530+qi+r)
                rq=average_model_stats([model_stat(e6_rows,'q_rescue',f'randrem{seed}_r{r}',2,qz,condition_ids=avail,seed=SEED+540+qi+r+seed) for seed in WITHIN_SHARED_RANDOM_SEEDS])
                rj=average_model_stats([model_stat(e6_rows,'joint',f'randrem{seed}_r{r}',2,qz,condition_ids=avail,seed=SEED+550+qi+r+seed) for seed in WITHIN_SHARED_RANDOM_SEEDS])
                qzout[str(r)]={'available_conditions':len(avail),'q_net_necessity':paired_model_difference(fullq,remq,SEED+560+qi+r),'joint_net_necessity':paired_model_difference(fullj,remj,SEED+570+qi+r),'q_specificity':paired_model_difference(rq,remq,SEED+580+qi+r),'joint_specificity':paired_model_difference(rj,remj,SEED+590+qi+r),'remainder_q':{k:remq[k] for k in ['mean','ci95','n_models']},'remainder_joint':{k:remj[k] for k in ['mean','ci95','n_models']}}
            summary['headline']['E6_final'][qz]=qzout
        # A final causal control with explicit availability, plus fold-level
        # geometry summarized independently of flip counts.
        summary['headline']['A_final']={}
        for qi,qz in enumerate(['gptq','awq','rtn']):
            summary['headline']['A_final'][qz]={}
            for method in sorted(set(r['method'] for r in A_rows)):
                hx=model_stat(A_rows,'q_rescue',method,2,qz,seed=SEED+600+qi+stable_hash(method)%97); hj=model_stat(A_rows,'joint',method,2,qz,seed=SEED+700+qi+stable_hash(method)%97)
                avail_conditions=len({r['condition_id'] for r in A_rows if r['quantizer']==qz and int(r['depth_index'])==2 and r['method']==method})
                summary['headline']['A_final'][qz][method]={'q_rescue':{k:hx[k] for k in ['mean','ci95','n_models']},'joint':{k:hj[k] for k in ['mean','ci95','n_models']},'available_conditions':avail_conditions}
        summary['headline']['A_geometry_final']={}
        for qz in ['gptq','awq','rtn']:
            summary['headline']['A_geometry_final'][qz]={}
            for metric in ['fisher95_rank','fisher95_rank_fraction','shared_rank','shared_rank_fraction','shared_fisher95_overlap','shared_fisher95_overlap_random_expectation','shared_fisher95_overlap_excess','shared_fisher95_overlap_chance_adjusted','core16_fisher95_overlap','core16_fisher95_overlap_random_expectation','core16_fisher95_overlap_excess','core16_fisher95_overlap_chance_adjusted','core32_fisher95_overlap','core32_fisher95_overlap_random_expectation','core32_fisher95_overlap_excess','core32_fisher95_overlap_chance_adjusted']:
                h=hierarchical(A_geometry,metric,depth=2,qz=qz).get(qz)
                summary['headline']['A_geometry_final'][qz][metric]=None if not h else {'mean':h['mean'],'model_values':h['model_values'],'n_models':len(h['model_values'])}
        # Fisher/shared geometry is FP-only in this open-vocabulary design and
        # therefore does not scientifically vary by quantizer. Report a deduplicated
        # model-level global summary in addition to the condition-aligned raw table.
        summary['headline']['A_geometry_final_global']={}
        geom_unique={}
        for r in A_geometry:
            geom_unique[(r['model_tag'],int(r['depth_index']),int(r['fold']))]=r
        for metric in ['fisher95_rank','fisher95_rank_fraction','shared_rank','shared_rank_fraction','shared_fisher95_overlap','shared_fisher95_overlap_random_expectation','shared_fisher95_overlap_excess','shared_fisher95_overlap_chance_adjusted','core16_fisher95_overlap','core16_fisher95_overlap_random_expectation','core16_fisher95_overlap_excess','core16_fisher95_overlap_chance_adjusted','core32_fisher95_overlap','core32_fisher95_overlap_random_expectation','core32_fisher95_overlap_excess','core32_fisher95_overlap_chance_adjusted']:
            mm=defaultdict(list)
            for r in geom_unique.values():
                if int(r['depth_index'])==2 and r.get(metric) is not None: mm[r['model_tag']].append(float(r[metric]))
            model_map={m:float(np.mean(v)) for m,v in mm.items() if v}
            vals=[model_map[m] for m in sorted(model_map)]
            summary['headline']['A_geometry_final_global'][metric]=None if not vals else {'mean':float(np.mean(vals)),'ci95':bootstrap(vals,seed=SEED+800+stable_hash(metric)%101),'n_models':len(vals),'model_map':model_map}
        # Leave-one-task-out aggregation for shared final. The shared basis is
        # intentionally NOT refit; this is an evaluation-aggregation robustness check.
        summary['headline']['LOTO_shared_final']={'definition':'leave-one-task-out aggregation; same frozen three-task shared basis'}
        for qz in ['gptq','awq','rtn']:
            summary['headline']['LOTO_shared_final'][qz]={t:{'q_rescue':hierarchical(main_rows,'q_rescue',method='shared',depth=2,qz=qz,tasks=[x for x in TASKS if x!=t]).get(qz,{}).get('mean'),'joint':hierarchical(main_rows,'joint',method='shared',depth=2,qz=qz,tasks=[x for x in TASKS if x!=t]).get(qz,{}).get('mean')} for t in TASKS}
    save_json(out/'SUMMARY.json',summary)
    expected_counts={'basis_targets':len(reg['smoke']['basis_indices']) if mode=='smoke' else 30,'causal_cells':len(reg['smoke']['cell_indices']) if mode=='smoke' else 75,'fisher_models':len(reg['smoke']['model_indices']) if mode=='smoke' else 5,'A_cells':len(reg['smoke']['cell_indices']) if mode=='smoke' else 75}
    observed_counts={'basis_targets':len(basis_indices),'causal_cells':len(cells),'fisher_models':len(models),'A_cells':len(cells)}
    if observed_counts!=expected_counts: raise RuntimeError(f'summary scope count mismatch expected={expected_counts} observed={observed_counts}')
    audit={'status':'PASS','mode':mode,'expected':expected_counts,'observed':observed_counts,'summary_sha256':sha256_file(out/'SUMMARY.json'),'mechanism_contract_sha256':sha256_file(MECH_CONTRACT),'mechanism_registry_sha256':sha256_file(MECH_REGISTRY),'code_manifest_sha256':code_manifest_sha(),'runtime_source_provenance_sha256':sha256_file(RUNTIME_SOURCE_PROVENANCE),'upstream_collection_integrity_sha256':sha256_file(UPSTREAM_COLLECTION_INTEGRITY),'errors':[]}
    apath=MECH/'audits'/f'ZERO_GAP_{mode.upper()}.json';save_json(apath,audit)
    # Small scientific package, no giant raw hidden states. Include the full
    # frozen provenance chain needed to interpret or audit the CSV summaries.
    pkg=MECH/'shared'/f'open_vocab_mechanism_{mode}_scientific_results.tar.gz'
    extra=[MECH_CONTRACT,MECH_REGISTRY,CODE_MANIFEST,RUNTIME_SOURCE_PROVENANCE,UPSTREAM_COLLECTION_INTEGRITY,O1_AUDIT,DATASET_CONTRACT,COLLECTION_REGISTRY,apath,out/'SUMMARY.json']
    o1_erratum=OV/'protocol/O1_IMPLEMENTATION_ERRATUM_20260815.md'
    if o1_erratum.is_file(): extra.append(o1_erratum)
    manifest_files=[]
    for root in [MECH/'bases'/mode,MECH/'causal'/mode,MECH/'fisher'/mode,MECH/'A'/mode]:
        manifest_files.extend(sorted(root.rglob('manifest.json')))
    fold_files=sorted((MECH/'protocol/folds').glob('*.jsonl'))
    code_files=[]
    for rel in load_json(CODE_MANIFEST).get('files',{}):
        cp=MECH/rel
        if cp.is_file():code_files.append(cp)
    with tarfile.open(pkg,'w:gz') as tf:
        for p in extra+list(out.glob('*.csv'))+manifest_files+fold_files+code_files:
            if p.is_relative_to(MECH): arc=str(p.relative_to(MECH))
            else: arc='upstream/'+p.name
            tf.add(p,arcname=arc)
        # Bundle the exact external runtime Python source bytes, not just hashes.
        rp=load_json(RUNTIME_SOURCE_PROVENANCE)
        for qz,files in rp['quantizers'].items():
            for fn,meta in files.items():
                tf.add(Path(meta['path']),arcname=f'runtime_source/{qz}/{fn}')
        # O1 collection tensors are intentionally excluded for size, but their
        # 30 small PASS manifests are included alongside the integrity hashes.
        ui=load_json(UPSTREAM_COLLECTION_INTEGRITY)
        for tid,tmeta in ui['targets'].items():
            tf.add(Path(tmeta['manifest_path']),arcname=f'upstream/o1_manifests/{tid}/manifest.json')
    print('OPEN_VOCAB_MECHANISM_SUMMARY_PASS=true',mode)
    print('ZERO_GAP_AUDIT=',apath,sha256_file(apath));print('SCIENTIFIC_PACKAGE=',pkg,sha256_file(pkg))
    if mode=='smoke':print('UNIFIED_E1_E6_A_B_SMOKE_PASS=true')
    else:print('UNIFIED_E1_E6_A_B_FULL_PASS=true')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['smoke','full'],required=True);args=ap.parse_args();summarize(args.mode)
