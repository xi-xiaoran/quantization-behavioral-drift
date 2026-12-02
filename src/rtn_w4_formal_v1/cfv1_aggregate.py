#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cfv1_pipeline_common import (
    AMBIENT_RANDOM_SEEDS, TASKS, WITHIN_SHARED_RANDOM_SEEDS, atomic_json,
    block_permutation, js_div, load_json, pct_ci, projector_overlap, read_jsonl,
    sha256_file, spearman,
)


def source_sha() -> str: return sha256_file(Path(__file__).resolve())


def safe_rate(v: np.ndarray, mask: np.ndarray | None = None):
    x = v if mask is None else v[mask]
    return None if len(x) == 0 else float(np.mean(x))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n")
        return
    keys=[]
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)


def main_events(payload, method: str):
    names=payload["main_method_names"]; i=names.index(method); fp=payload["fp_pred"].numpy(); q=payload["q_pred"].numpy(); qa=payload["main_q_pred"][:,i].numpy(); fa=payload["main_fp_pred"][:,i].numpy(); flip=fp!=q; stable=~flip
    qr=(qa==fp)&flip; fi=(fa==q)&flip; jo=qr&fi; qh=(qa!=fp)&stable; fh=(fa!=q)&stable
    return {"flip":flip,"stable":stable,"q":qr,"fp":fi,"joint":jo,"qh":qh,"fh":fh}


def event_metrics(payload, method: str):
    e=main_events(payload,method); fm=e["flip"]; sm=e["stable"]
    return {"flips":int(fm.sum()),"stable":int(sm.sum()),"q_rescue":safe_rate(e["q"],fm),"fp_induce":safe_rate(e["fp"],fm),"joint":safe_rate(e["joint"],fm),"q_harm":safe_rate(e["qh"],sm),"fp_harm":safe_rate(e["fh"],sm)}


def random_main_metrics(payload):
    ms=[event_metrics(payload,f"random{s}") for s in AMBIENT_RANDOM_SEEDS]
    out={"flips":ms[0]["flips"],"stable":ms[0]["stable"]}
    for k in ("q_rescue","fp_induce","joint","q_harm","fp_harm"):
        vals=[m[k] for m in ms if m[k] is not None]; out[k]=None if not vals else float(np.mean(vals))
    return out


def overlap_capture(payload):
    sh=main_events(payload,"shared"); fu=main_events(payload,"full"); flip=sh["flip"]; out={}
    for key in ("q","fp","joint"):
        s=sh[key]&flip; f=fu[key]&flip; inter=s&f; union=s|f; sc=int(s.sum()); fc=int(f.sum()); ic=int(inter.sum()); uc=int(union.sum()); den=int(flip.sum())
        out[key]={"shared_count":sc,"full_count":fc,"intersection":ic,"shared_rate":sc/den if den else None,"full_rate":fc/den if den else None,"shared_over_full_rate_ratio":sc/fc if fc else None,"recall_of_full":ic/fc if fc else None,"precision_to_full":ic/sc if sc else None,"jaccard":ic/uc if uc else None}
    return out


def concat_payloads(payloads: list[dict[str,Any]]) -> dict[str,Any]:
    # Main methods are identical; E5/E6 names/rank plans are condition-layer identical across tasks.
    if not payloads: raise RuntimeError("empty payload concat")
    base=payloads[0]; out={k:base[k] for k in ("main_method_names","e5_method_names","e5_rank_plan","e6_requested_ranks","e6_available_ranks","e6_method_names")}
    for k in ("fp_pred","q_pred","gold_idx","main_q_pred","main_fp_pred"):
        out[k]=torch.cat([p[k] for p in payloads],0)
    # Rebuild flip-only E5/E6 arrays while preserving task concatenation.
    out["e5_q_pred"]=torch.cat([p["e5_q_pred"] for p in payloads],0); out["e5_fp_pred"]=torch.cat([p["e5_fp_pred"] for p in payloads],0); out["e6_q_pred"]=torch.cat([p["e6_q_pred"] for p in payloads],0); out["e6_fp_pred"]=torch.cat([p["e6_fp_pred"] for p in payloads],0)
    # For the concatenated baseline, flip rows align with e5/e6 row order by construction.
    return out


def e5_arrays(payload):
    fp=payload["fp_pred"].numpy(); q=payload["q_pred"].numpy(); flip=fp!=q; fpf=fp[flip]; qf=q[flip]; names=payload["e5_method_names"]; qp=payload["e5_q_pred"].numpy(); ff=payload["e5_fp_pred"].numpy();
    if len(fpf)!=qp.shape[0]: raise RuntimeError("E5 flip alignment mismatch")
    def vec(name):
        i=names.index(name); qe=(qp[:,i]==fpf).astype(float); fe=(ff[:,i]==qf).astype(float); return qe,fe,qe*fe
    return vec


def effective_endpoint(rates: list[float], labels: list[Any], reference: float, threshold: float):
    if not np.isfinite(reference) or reference<=0: return None
    target=threshold*reference
    for label,rate in zip(labels,rates):
        if float(rate)>=target: return label
    return None


def bootstrap_e5(payload, n_boot:int, seed:int):
    fp=payload["fp_pred"].numpy(); q=payload["q_pred"].numpy(); flip=fp!=q; nflip=int(flip.sum()); plan=payload["e5_rank_plan"]; tested=[int(x) for x in plan["tested_grid_ranks"]]; names=payload["e5_method_names"]
    if nflip==0: return {"natural_flips":0,"inferential_status":"NA_ZERO_EVENTS","observed":{},"bootstrap":{}}
    vec=e5_arrays(payload); labels=[]; qcols=[]; jcols=[]; qrandcols={}; jrandcols={}
    for r in tested:
        qe,fe,jo=vec(f"prefix_r{r}"); labels.append(r); qcols.append(qe); jcols.append(jo)
        if plan.get("full_equivalent_grid_rank") != r:
            qr=[];jr=[]
            for s in WITHIN_SHARED_RANDOM_SEEDS:
                a,b,c=vec(f"rand{s}_r{r}"); qr.append(a); jr.append(c)
            qrandcols[r]=np.mean(qr,axis=0); jrandcols[r]=np.mean(jr,axis=0)
    # Full-available E5 reference is exactly the already-computed E3 main shared patch; never rerun it.
    mi=payload["main_method_names"].index("shared"); fpf=fp[flip]; qf=q[flip]; qfull=(payload["main_q_pred"][:,mi].numpy()[flip]==fpf).astype(float); ffull=(payload["main_fp_pred"][:,mi].numpy()[flip]==qf).astype(float); jfull=qfull*ffull
    # Full-available is the denominator/reference only. Effective rank remains the smallest
    # TESTED available grid rank reaching the threshold, faithful to discovery semantics.
    labels_full=labels+["full_available"]; Q=np.stack(qcols+[qfull],axis=1); J=np.stack(jcols+[jfull],axis=1)
    observed_q=Q.mean(0); observed_j=J.mean(0); refq=float(observed_q[-1]); refj=float(observed_j[-1])
    observed={"q_rates":dict(zip(map(str,labels_full),map(float,observed_q))),"joint_rates":dict(zip(map(str,labels_full),map(float,observed_j))),"q80":effective_endpoint(observed_q[:-1],labels,refq,.8),"q90":effective_endpoint(observed_q[:-1],labels,refq,.9),"joint80":effective_endpoint(observed_j[:-1],labels,refj,.8),"joint90":effective_endpoint(observed_j[:-1],labels,refj,.9),"rank_advantage":{}}
    for ri,r in enumerate(tested):
        if r in qrandcols:
            observed["rank_advantage"][str(r)]={"q_prefix_minus_random":float(observed_q[ri]-qrandcols[r].mean()),"joint_prefix_minus_random":float(observed_j[ri]-jrandcols[r].mean())}
        else:
            observed["rank_advantage"][str(r)]={"q_prefix_minus_random":None,"joint_prefix_minus_random":None,"note":"full-equivalent shared rank; random rotation spans the same full shared space"}
    rng=np.random.default_rng(seed); endpoints={k:[] for k in ("q80","q90","joint80","joint90")}; adv={r:{"q":[],"joint":[]} for r in tested if r in qrandcols}
    done=0; chunk=250
    while done<n_boot:
        b=min(chunk,n_boot-done); idx=rng.integers(0,nflip,size=(b,nflip)); qrate=Q[idx].mean(axis=1); jrate=J[idx].mean(axis=1)
        qrr={r:qrandcols[r][idx].mean(axis=1) for r in qrandcols}; jrr={r:jrandcols[r][idx].mean(axis=1) for r in jrandcols}
        for bi in range(b):
            qr=qrate[bi]; jr=jrate[bi]
            endpoints["q80"].append(effective_endpoint(qr[:-1],labels,float(qr[-1]),.8)); endpoints["q90"].append(effective_endpoint(qr[:-1],labels,float(qr[-1]),.9)); endpoints["joint80"].append(effective_endpoint(jr[:-1],labels,float(jr[-1]),.8)); endpoints["joint90"].append(effective_endpoint(jr[:-1],labels,float(jr[-1]),.9))
        for ri,r in enumerate(tested):
            if r in qrandcols:
                adv[r]["q"].extend((qrate[:,ri]-qrr[r]).tolist()); adv[r]["joint"].extend((jrate[:,ri]-jrr[r]).tolist())
        done+=b
    def endpoint_summary(vals):
        c=Counter("NA" if x is None else str(x) for x in vals); return {"histogram":dict(c),"valid_fraction":float(sum(x is not None for x in vals)/len(vals))}
    boot={"effective_rank":{k:endpoint_summary(v) for k,v in endpoints.items()},"rank_advantage":{}}
    for r in tested:
        if r in adv:
            boot["rank_advantage"][str(r)]={"q_prefix_minus_random_ci":pct_ci(np.asarray(adv[r]["q"])),"joint_prefix_minus_random_ci":pct_ci(np.asarray(adv[r]["joint"])),"q_probability_positive":float(np.mean(np.asarray(adv[r]["q"])>0)),"joint_probability_positive":float(np.mean(np.asarray(adv[r]["joint"])>0))}
        else:
            boot["rank_advantage"][str(r)]={"status":"NA_FULL_EQUIVALENT"}
    return {"natural_flips":nflip,"inferential_status":"AVAILABLE","rank_plan":plan,"observed":observed,"bootstrap":boot}

def bootstrap_diff(a:np.ndarray,b:np.ndarray,n_boot:int,seed:int):
    n=len(a)
    if n==0:return {"observed":None,"ci":None,"probability_positive":None,"n":0}
    d=a-b; rng=np.random.default_rng(seed); vals=np.empty(n_boot); done=0; chunk=250
    while done<n_boot:
        bs=min(chunk,n_boot-done); idx=rng.integers(0,n,size=(bs,n)); vals[done:done+bs]=d[idx].mean(axis=1); done+=bs
    return {"observed":float(d.mean()),"ci":pct_ci(vals),"probability_positive":float(np.mean(vals>0)),"n":n}


def e6_summary(payload,n_boot:int,seed:int):
    fp=payload["fp_pred"].numpy(); q=payload["q_pred"].numpy(); flip=fp!=q; fpf=fp[flip]; qf=q[flip]; n=len(fpf); names=payload["e6_method_names"]; qp=payload["e6_q_pred"].numpy(); ff=payload["e6_fp_pred"].numpy(); full_i=payload["main_method_names"].index("full"); fullq=payload["main_q_pred"][:,full_i].numpy()[flip]; fullf=payload["main_fp_pred"][:,full_i].numpy()[flip]; fullqe=(fullq==fpf).astype(float); fullfe=(fullf==qf).astype(float); fulljo=fullqe*fullfe
    out={"natural_flips":n,"requested_ranks":payload["e6_requested_ranks"],"available_ranks":payload["e6_available_ranks"],"ranks":{}}
    if n==0: out["inferential_status"]="NA_ZERO_EVENTS"; return out
    out["inferential_status"]="AVAILABLE"
    for r in payload["e6_requested_ranks"]:
        if r not in payload["e6_available_ranks"]: out["ranks"][str(r)]={"status":"NA_RANK_UNAVAILABLE"}; continue
        i=names.index(f"remainder_r{r}"); rq=(qp[:,i]==fpf).astype(float); rf=(ff[:,i]==qf).astype(float); rj=rq*rf; qrand=[]; jrand=[]
        for s in WITHIN_SHARED_RANDOM_SEEDS:
            j=names.index(f"randrem{s}_r{r}"); xq=(qp[:,j]==fpf).astype(float); xf=(ff[:,j]==qf).astype(float); qrand.append(xq); jrand.append(xq*xf)
        qrand=np.mean(qrand,axis=0); jrand=np.mean(jrand,axis=0)
        out["ranks"][str(r)]={"status":"AVAILABLE","full_q_exact":float(fullqe.mean()),"remainder_q_exact":float(rq.mean()),"full_joint_exact":float(fulljo.mean()),"remainder_joint_exact":float(rj.mean()),"q_net_necessity":bootstrap_diff(fullqe,rq,n_boot,seed+r*10+1),"joint_net_necessity":bootstrap_diff(fulljo,rj,n_boot,seed+r*10+2),"q_random_removal_minus_true_remainder":bootstrap_diff(qrand,rq,n_boot,seed+r*10+3),"joint_random_removal_minus_true_remainder":bootstrap_diff(jrand,rj,n_boot,seed+r*10+4)}
    return out


def geometry_for(fp_bases,q_bases,layer:int):
    fps=[fp_bases["layers"][str(layer)][str(f)]["basis"].float() for f in range(5)]; qs=[q_bases["layers"][str(layer)][str(f)]["basis"].float() for f in range(5)]; fpw=[projector_overlap(fps[a],fps[b]) for a,b in itertools.combinations(range(5),2)]; qw=[projector_overlap(qs[a],qs[b]) for a,b in itertools.combinations(range(5),2)]; cross=[projector_overlap(fps[f],qs[f]) for f in range(5)]; gap=min(float(np.median(fpw)),float(np.median(qw)))-float(np.median(cross)); within_pool=np.asarray(fpw+qw); strong=bool(gap>.10 and max(cross)<float(np.quantile(within_pool,.25)))
    return {"fp_within_median":float(np.median(fpw)),"q_within_median":float(np.median(qw)),"fp_q_cross_median":float(np.median(cross)),"geometry_gap":gap,"strong_damage_flag":strong,"fp_within":fpw,"q_within":qw,"cross_same_fold":cross}


def e1_pair(fp_beh,q_beh):
    if [x["id"] for x in fp_beh]!=[x["id"] for x in q_beh]: raise RuntimeError("E1 row mismatch")
    n=len(fp_beh); fpa=np.mean([x["correct"] for x in fp_beh]); qa=np.mean([x["correct"] for x in q_beh]); flips=[]; js=[]; md=[]; trans={"fp_correct_q_wrong":0,"fp_wrong_q_correct":0,"both_correct_prediction_changed":0,"both_wrong_prediction_changed":0}
    for f,q in zip(fp_beh,q_beh):
        fl=int(f["pred_idx"]!=q["pred_idx"]); flips.append(fl); js.append(js_div(f["candidate_probs"],q["candidate_probs"])); md.append(abs(float(q["margin"])-float(f["margin"])))
        if f["correct"] and not q["correct"]:trans["fp_correct_q_wrong"]+=1
        if not f["correct"] and q["correct"]:trans["fp_wrong_q_correct"]+=1
        if f["correct"] and q["correct"] and fl:trans["both_correct_prediction_changed"]+=1
        if not f["correct"] and not q["correct"] and fl:trans["both_wrong_prediction_changed"]+=1
    return {"n":n,"fp_accuracy":float(fpa),"q_accuracy":float(qa),"accuracy_gap_q_minus_fp":float(qa-fpa),"flip_count":int(sum(flips)),"flip_rate":float(np.mean(flips)),"mean_prob_js":float(np.mean(js)),"median_prob_js":float(np.median(js)),"mean_abs_margin_drift":float(np.mean(md)),"transitions":trans}


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--workspace",required=True); ap.add_argument("--input-root"); ap.add_argument("--output-root"); ap.add_argument("--technical-smoke",action="store_true"); args=ap.parse_args(); ws=Path(args.workspace).resolve(); reg=load_json(ws/"registry"/"phase1_mechanism_pipeline_registry_v1.json"); contract=load_json(ws/"protocol"/"phase1_mechanism_contract_v1.json"); root=Path(args.input_root).resolve() if args.input_root else ws/"outputs"/"phase1_mechanism_v1"; outroot=Path(args.output_root).resolve() if args.output_root else ws/"outputs"/"phase1_mechanism_v1"; out=outroot/"summary"; out.mkdir(parents=True,exist_ok=True); nboot=500 if args.technical_smoke else int(contract["statistics"]["paired_bootstrap_replicates"]); nperm=2000 if args.technical_smoke else int(contract["statistics"]["permutation_samples"])
    e1rows=[]; layer_rows=[]; task_layer_rows=[]; e2_detail={}; e5_all={}; e6_all={}
    active_conditions = reg["conditions"][:1] if args.technical_smoke else reg["conditions"]
    for c in active_conditions:
        cid=c["condition_id"]; model=c["model_tag"]; fp_tid=f"fp__{model}"; q_tid=f"q__{cid}"; fpc=root/"collection"/fp_tid; qc=root/"collection"/q_tid; fpb=torch.load(root/"basis"/fp_tid/"bases.pt",map_location="cpu",weights_only=False); qb=torch.load(root/"basis"/q_tid/"bases.pt",map_location="cpu",weights_only=False)
        # E1
        e1_task=[]
        for t in TASKS:
            m=e1_pair(read_jsonl(fpc/t/"behavior.jsonl"),read_jsonl(qc/t/"behavior.jsonl")); r={"condition_id":cid,"model_tag":model,"calibration_source":c["calibration_source"],"task":t,**m}; e1rows.append(r); e1_task.append((t,m))
        # Overall E1 by concatenating behavior rows.
        fb=[];qbv=[]
        for t in TASKS: fb+=read_jsonl(fpc/t/"behavior.jsonl"); qbv+=read_jsonl(qc/t/"behavior.jsonl")
        e1rows.append({"condition_id":cid,"model_tag":model,"calibration_source":c["calibration_source"],"task":"ALL",**e1_pair(fb,qbv)})
        mentry=next(x for x in reg["models"] if x["model_tag"]==model)
        for li,layer in enumerate(mentry["selected_layers"]):
            payloads=[]
            for t in TASKS:
                p=torch.load(root/"causal"/cid/f"layer_{layer}"/t/"causal.pt",map_location="cpu",weights_only=False); payloads.append(p)
                sh=event_metrics(p,"shared"); co=event_metrics(p,"complement"); qs=event_metrics(p,"qshared"); rn=random_main_metrics(p); fu=event_metrics(p,"full"); cap=overlap_capture(p)
                task_layer_rows.append({"condition_id":cid,"model_tag":model,"calibration_source":c["calibration_source"],"task":t,"layer":layer,"depth":float(mentry["selected_depth_fractions"][li]),"flips":sh["flips"],"shared_q":sh["q_rescue"],"shared_fp":sh["fp_induce"],"random_q":rn["q_rescue"],"random_fp":rn["fp_induce"],"complement_q":co["q_rescue"],"complement_fp":co["fp_induce"],"qshared_q":qs["q_rescue"],"qshared_fp":qs["fp_induce"],"full_q":fu["q_rescue"],"full_fp":fu["fp_induce"],"q_minus_random":None if sh["q_rescue"] is None else sh["q_rescue"]-rn["q_rescue"],"fp_minus_random":None if sh["fp_induce"] is None else sh["fp_induce"]-rn["fp_induce"],"q_minus_complement":None if sh["q_rescue"] is None else sh["q_rescue"]-co["q_rescue"],"fp_minus_complement":None if sh["fp_induce"] is None else sh["fp_induce"]-co["fp_induce"],"shared_joint":sh["joint"],"random_joint":rn["joint"],"complement_joint":co["joint"],"qshared_joint":qs["joint"],"full_joint":fu["joint"],"joint_minus_random":None if sh["joint"] is None else sh["joint"]-rn["joint"],"joint_minus_complement":None if sh["joint"] is None else sh["joint"]-co["joint"],"q_harm":sh["q_harm"],"fp_harm":sh["fp_harm"]})
                key=f"{cid}|L{layer}|{t}"; e5_all[key]=bootstrap_e5(p,nboot,4242+li*100+len(e5_all)); e6_all[key]=e6_summary(p,nboot,4242+li*100+len(e6_all))
            pooled=concat_payloads(payloads); sh=event_metrics(pooled,"shared"); co=event_metrics(pooled,"complement"); qs=event_metrics(pooled,"qshared"); rn=random_main_metrics(pooled); fu=event_metrics(pooled,"full"); cap=overlap_capture(pooled); geo=geometry_for(fpb,qb,layer); e2_detail[f"{cid}|L{layer}"]=geo
            lr={"condition_id":cid,"model_tag":model,"calibration_source":c["calibration_source"],"layer":layer,"depth":float(mentry["selected_depth_fractions"][li]),"geometry_gap":geo["geometry_gap"],"geometry_cross":geo["fp_q_cross_median"],"strong_geometry_damage":geo["strong_damage_flag"],"flips":sh["flips"],"shared_q":sh["q_rescue"],"shared_fp":sh["fp_induce"],"random_q":rn["q_rescue"],"random_fp":rn["fp_induce"],"complement_q":co["q_rescue"],"complement_fp":co["fp_induce"],"qshared_q":qs["q_rescue"],"qshared_fp":qs["fp_induce"],"full_q":fu["q_rescue"],"full_fp":fu["fp_induce"],"q_minus_random":None if sh["q_rescue"] is None else sh["q_rescue"]-rn["q_rescue"],"fp_minus_random":None if sh["fp_induce"] is None else sh["fp_induce"]-rn["fp_induce"],"q_minus_complement":None if sh["q_rescue"] is None else sh["q_rescue"]-co["q_rescue"],"fp_minus_complement":None if sh["fp_induce"] is None else sh["fp_induce"]-co["fp_induce"],"shared_joint":sh["joint"],"random_joint":rn["joint"],"complement_joint":co["joint"],"qshared_joint":qs["joint"],"full_joint":fu["joint"],"joint_minus_random":None if sh["joint"] is None else sh["joint"]-rn["joint"],"joint_minus_complement":None if sh["joint"] is None else sh["joint"]-co["joint"],"shared_q_harm":sh["q_harm"],"shared_fp_harm":sh["fp_harm"],"random_q_harm":rn["q_harm"],"random_fp_harm":rn["fp_harm"],"q_selectivity":None if sh["q_rescue"] is None or sh["q_harm"] is None else sh["q_rescue"]-sh["q_harm"],"fp_selectivity":None if sh["fp_induce"] is None or sh["fp_harm"] is None else sh["fp_induce"]-sh["fp_harm"],"q_shared_full_ratio":cap["q"]["shared_over_full_rate_ratio"],"q_recall_of_full":cap["q"]["recall_of_full"],"fp_shared_full_ratio":cap["fp"]["shared_over_full_rate_ratio"],"fp_recall_of_full":cap["fp"]["recall_of_full"],"joint_shared_full_ratio":cap["joint"]["shared_over_full_rate_ratio"],"joint_recall_of_full":cap["joint"]["recall_of_full"]}; layer_rows.append(lr); e5_all[f"{cid}|L{layer}|ALL"]=bootstrap_e5(pooled,nboot,4242+li*100+len(e5_all)); e6_all[f"{cid}|L{layer}|ALL"]=e6_summary(pooled,nboot,4242+li*100+len(e6_all))
    # Depth trends, condition blocks and condition×task blocks.
    def cond_blocks(metric):
        d={}
        for c in active_conditions:
            rr=sorted([r for r in layer_rows if r["condition_id"]==c["condition_id"]],key=lambda x:x["depth"])
            if len(rr)==3 and all(r[metric] is not None for r in rr): d[c["condition_id"]]=(np.asarray([r["depth"] for r in rr]),np.asarray([r[metric] for r in rr],float))
        return d
    trend_metrics=["geometry_gap","shared_q","shared_fp","random_q","random_fp","full_q","full_fp","q_minus_random","fp_minus_random","q_minus_complement","fp_minus_complement","shared_joint","joint_minus_random","joint_minus_complement","q_selectivity","fp_selectivity","q_shared_full_ratio","fp_shared_full_ratio","q_recall_of_full","fp_recall_of_full"]
    trends={f"depth_vs_{m}":block_permutation(cond_blocks(m),4242+1000+i,nperm) for i,m in enumerate(trend_metrics)}
    # Damage-vs-leverage dissociation as within-condition depth association.
    def damage_blocks(metric):
        d={}
        for c in active_conditions:
            rr=sorted([r for r in layer_rows if r["condition_id"]==c["condition_id"]],key=lambda x:x["depth"])
            if len(rr)==3 and all(r[metric] is not None for r in rr): d[c["condition_id"]]=(np.asarray([r["geometry_gap"] for r in rr]),np.asarray([r[metric] for r in rr]))
        return d
    geometry_vs_q_shared=block_permutation(damage_blocks("shared_q"),4242+9000,nperm)
    geometry_vs_fp_shared=block_permutation(damage_blocks("shared_fp"),4242+9001,nperm)
    geometry_vs_joint_shared=block_permutation(damage_blocks("shared_joint"),4242+9002,nperm)
    def task_blocks(metric,excluded=None):
        d={}
        for c in active_conditions:
            for t in TASKS:
                if t==excluded:continue
                rr=sorted([r for r in task_layer_rows if r["condition_id"]==c["condition_id"] and r["task"]==t],key=lambda x:x["depth"])
                if len(rr)==3 and min(r["flips"] for r in rr)>0 and all(r[metric] is not None for r in rr): d[f"{c['condition_id']}|{t}"]=(np.asarray([r["depth"] for r in rr]),np.asarray([r[metric] for r in rr],float))
        return d
    task_trends={f"depth_vs_{m}":block_permutation(task_blocks(m),4242+10000+i,nperm) for i,m in enumerate(["q_minus_random","q_minus_complement","joint_minus_random","joint_minus_complement"])}
    loto={}
    for ti,t in enumerate(TASKS): loto[t]={f"depth_vs_{m}":block_permutation(task_blocks(m,t),4242+20000+ti*100+i,nperm) for i,m in enumerate(["q_minus_random","joint_minus_random"])}
    summary={"status":"PASS","protocol":"confirmatory_generalization_v1_phase1_mechanism_v1","technical_smoke":bool(args.technical_smoke),"n_conditions":len(active_conditions),"n_tasks":5,"E1_rows":len(e1rows),"condition_layer_rows":len(layer_rows),"task_layer_rows":len(task_layer_rows),"E2_E4_trends":trends,"geometry_vs_q_shared":geometry_vs_q_shared,"geometry_vs_fp_shared":geometry_vs_fp_shared,"geometry_vs_joint_shared":geometry_vs_joint_shared,"task_block_trends":task_trends,"leave_one_task_out":loto,"bootstrap_replicates":nboot,"permutation_samples":nperm,"E5":e5_all,"E6":e6_all,"source_code_sha256":source_sha()}
    atomic_json(out/"phase1_summary.json",summary); write_csv(out/"e1_behavior.csv",e1rows); write_csv(out/"condition_layer_metrics.csv",layer_rows); write_csv(out/"task_layer_metrics.csv",task_layer_rows); atomic_json(out/"e2_geometry.json",e2_detail); atomic_json(out/"e5_rank_bootstrap.json",e5_all); atomic_json(out/"e6_necessity.json",e6_all)
    print("PHASE1_MECHANISM_AGGREGATE_PASS=true","technical_smoke=",args.technical_smoke,"conditions=",len(active_conditions),"layer_rows=",len(layer_rows),"bootstrap=",nboot,"perm=",nperm)

if __name__=="__main__": main()
