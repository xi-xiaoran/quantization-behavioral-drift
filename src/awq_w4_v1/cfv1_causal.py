#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cfv1_pipeline_common import (
    AMBIENT_RANDOM_SEEDS, WITHIN_SHARED_RANDOM_SEEDS, LABELS, TASKS,
    atomic_json, atomic_torch_save, build_prompt, choose_rank_plan,
    embedding_device, free_model, get_transformer_layers, load_json, match_norm,
    projection, random_orthonormal_basis, random_rotation, read_jsonl, sha256_file,
)

MAIN_METHODS = ("shared", "complement", "qshared", "random11", "random23", "random47", "full")


def source_sha() -> str:
    return sha256_file(Path(__file__).resolve())


def load_target(reg: dict[str, Any], target_id: str | None, target_map: str | None, target_index: int | None) -> dict[str, Any]:
    if target_id is not None:
        hits = [x for x in reg["causal_targets"] if x["target_id"] == target_id]
        if len(hits) != 1:
            raise RuntimeError(target_id)
        return hits[0]
    mapping = load_json(Path(target_map))
    return load_target(reg, mapping["targets"][int(target_index)], None, None)


def load_models(reg: dict[str, Any], target: dict[str, Any]):
    m = next(x for x in reg["models"] if x["model_tag"] == target["model_tag"])
    c = next(x for x in reg["conditions"] if x["condition_id"] == target["condition_id"])
    tok = AutoTokenizer.from_pretrained(m["fp_snapshot"], local_files_only=True, trust_remote_code=True, use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError("tokenizer has no pad/eos")
        tok.pad_token = tok.eos_token
    fp = AutoModelForCausalLM.from_pretrained(
        m["fp_snapshot"], local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.float16, device_map={"":0}, low_cpu_mem_usage=True,
    )
    from awq_deterministic_runtime import configure_autoawq_deterministic_gemm
    awq_runtime = configure_autoawq_deterministic_gemm()
    from awq import AutoAWQForCausalLM
    if str(c.get("quantizer", "")).lower() != "awq":
        raise RuntimeError(f"AWQ worker received non-AWQ condition: {c.get('quantizer')}")
    q_wrapper = AutoAWQForCausalLM.from_quantized(
        c["checkpoint_dir"],
        trust_remote_code=True,
        fuse_layers=False,
        use_exllama=False,
        use_exllama_v2=False,
        batch_size=1,
        safetensors=True,
        device_map={"": 0},
    )
    q = q_wrapper.model
    for model in (fp, q):
        model.eval()
        try: model.config.use_cache = False
        except Exception: pass
        for p in model.parameters(): p.requires_grad_(False)
    return fp, q, tok, m, c


def validate_label_ids(tok, m: dict[str, Any]) -> list[int]:
    lm = load_json(Path(m["choice_label_manifest"]))
    out = []
    for label in LABELS:
        ids = tok(" " + label, add_special_tokens=False).input_ids
        if len(ids) != 1 or int(ids[0]) != int(lm["label_tokens"][label]):
            raise RuntimeError(f"choice-label token drift {label}: {ids}")
        out.append(int(ids[0]))
    return out


def pad_inputs(token_lists: list[list[int]], pad_id: int, device: torch.device):
    b = len(token_lists); maxlen = max(len(x) for x in token_lists)
    ids = torch.full((b, maxlen), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((b, maxlen), dtype=torch.long, device=device)
    lengths = torch.empty(b, dtype=torch.long, device=device)
    for i, x in enumerate(token_lists):
        n = len(x); ids[i, :n] = torch.tensor(x, dtype=torch.long, device=device); mask[i, :n] = 1; lengths[i] = n
    return ids, mask, lengths


def run_patch_grid(model, token_lists: list[list[int]], option_counts: list[int], label_ids: list[int], layer_index: int,
                   patches: torch.Tensor, method_names: list[str], pad_id: int, initial_method_chunk: int = 8):
    """Run B rows x M patch methods, batching methods and preserving final-prompt-token semantics."""
    if patches.ndim != 3:
        raise RuntimeError(f"patch tensor must be [B,M,D], got {patches.shape}")
    B, M, _D = patches.shape
    if B != len(token_lists) or M != len(method_names):
        raise RuntimeError("patch grid shape mismatch")
    device = embedding_device(model)
    base_ids, base_mask, lengths = pad_inputs(token_lists, pad_id, device)
    layers = get_transformer_layers(model)
    layer = layers[layer_index]
    pred = torch.full((B, M), -1, dtype=torch.int16)
    margin = torch.full((B, M), float("nan"), dtype=torch.float32)
    method_chunk = max(1, min(initial_method_chunk, M))
    j = 0
    while j < M:
        mb = min(method_chunk, M - j)
        ids = base_ids.repeat_interleave(mb, dim=0)
        mask = base_mask.repeat_interleave(mb, dim=0)
        pos = (lengths - 1).repeat_interleave(mb)
        pc = patches[:, j:j+mb, :].reshape(B * mb, -1).contiguous()
        batch_idx = torch.arange(B * mb, device=device)

        def hook(_module, args, kwargs):
            if args:
                h = args[0]; mod = h.clone(); mod[batch_idx, pos, :] += pc.to(device=mod.device, dtype=mod.dtype)
                return (mod, *args[1:]), kwargs
            up = dict(kwargs); h = up["hidden_states"]; mod = h.clone(); mod[batch_idx, pos, :] += pc.to(device=mod.device, dtype=mod.dtype); up["hidden_states"] = mod
            return args, up

        hdl = layer.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            try:
                out = model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=False, return_dict=True)
                logits = out.logits[batch_idx, pos, :].float().reshape(B, mb, -1)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and method_chunk > 1:
                    method_chunk = max(1, method_chunk // 2)
                    torch.cuda.empty_cache()
                    continue
                raise
        finally:
            hdl.remove()
        for bi in range(B):
            opt = torch.tensor(label_ids[:option_counts[bi]], dtype=torch.long, device=logits.device)
            c = logits[bi].index_select(-1, opt)  # [mb,nopt]
            pr = torch.argmax(c, dim=-1)
            pred[bi, j:j+mb] = pr.detach().cpu().to(torch.int16)
            if c.shape[-1] >= 2:
                top = torch.topk(c, 2, dim=-1).values
                margin[bi, j:j+mb] = (top[:,0]-top[:,1]).detach().cpu()
            else:
                margin[bi, j:j+mb] = 0.0
        j += mb
    return pred, margin


def main_patch_tensor(fp_states: torch.Tensor, q_states: torch.Tensor, folds: list[int], fp_bases, q_bases, layer: int):
    rows = []
    shared_norms = []
    residual_norms = []
    ambient_cache = {}
    for i, fold in enumerate(folds):
        delta = (fp_states[i] - q_states[i]).float()
        Bf = fp_bases["layers"][str(layer)][str(fold)]["basis"].float()
        Bq = q_bases["layers"][str(layer)][str(fold)]["basis"].float()
        shared = projection(delta, Bf); sn = float(shared.norm()); comp = match_norm(delta - shared, sn); qsh = match_norm(projection(delta, Bq), sn)
        vals = [shared, comp, qsh]
        for seed in AMBIENT_RANDOM_SEEDS:
            key = (int(fold), int(seed))
            if key not in ambient_cache:
                d, k = Bf.shape
                ambient_cache[key] = random_orthonormal_basis(d, k, 4242 + layer * 100000 + int(fold) * 1000 + int(seed))
            vals.append(match_norm(projection(delta, ambient_cache[key]), sn))
        vals.append(delta)
        rows.append(torch.stack(vals, 0))
        shared_norms.append(sn); residual_norms.append(float(delta.norm()))
    return torch.stack(rows, 0), shared_norms, residual_norms


def e5_patch_tensor(fp_states: torch.Tensor, q_states: torch.Tensor, folds: list[int], fp_bases, layer: int, tested_ranks: list[int], full_equiv_rank: int | None):
    names = []
    for r in tested_ranks:
        names.append(f"prefix_r{r}")
        if full_equiv_rank != r:
            for seed in WITHIN_SHARED_RANDOM_SEEDS:
                names.append(f"rand{seed}_r{r}")
    rotation_cache = {}
    rows = []
    for i, fold in enumerate(folds):
        delta = (fp_states[i] - q_states[i]).float(); B = fp_bases["layers"][str(layer)][str(fold)]["basis"].float(); K = B.shape[1]
        vals = []
        for r in tested_ranks:
            core = projection(delta, B[:,:r]); cn = float(core.norm()); vals.append(core)
            if full_equiv_rank != r:
                for seed in WITHIN_SHARED_RANDOM_SEEDS:
                    key = (int(fold), int(seed), int(K))
                    if key not in rotation_cache:
                        rotation_cache[key] = random_rotation(K, 4242000 + layer * 10000 + int(fold) * 100 + int(seed))
                    sub = B @ rotation_cache[key][:,:r]
                    vals.append(match_norm(projection(delta, sub), cn))
        rows.append(torch.stack(vals, 0) if vals else torch.empty(0, delta.numel()))
    return names, torch.stack(rows, 0)

def e6_patch_tensor(fp_states: torch.Tensor, q_states: torch.Tensor, folds: list[int], fp_bases, layer: int, ranks: list[int]):
    names = []; rotation_cache = {}; rows = []; norm_rows = []
    for r in ranks:
        names.append(f"remainder_r{r}")
        for seed in WITHIN_SHARED_RANDOM_SEEDS:
            names.append(f"randrem{seed}_r{r}")
    for i, fold in enumerate(folds):
        delta = (fp_states[i] - q_states[i]).float(); B = fp_bases["layers"][str(layer)][str(fold)]["basis"].float(); K = B.shape[1]
        vals=[]; nr={}
        for r in ranks:
            core=projection(delta,B[:,:r]); cn=float(core.norm()); rem=delta-core; vals.append(rem)
            nr[str(r)]={"core_norm":cn,"remainder_norm":float(rem.norm()),"full_residual_norm":float(delta.norm())}
            for seed in WITHIN_SHARED_RANDOM_SEEDS:
                key=(int(fold),int(seed),int(K))
                if key not in rotation_cache:
                    rotation_cache[key]=random_rotation(K,4242000+layer*10000+int(fold)*100+int(seed))
                sub=B@rotation_cache[key][:,:r]; removed=match_norm(projection(delta,sub),cn); vals.append(delta-removed)
        rows.append(torch.stack(vals,0)); norm_rows.append(nr)
    if not names:
        return [], torch.empty(len(folds),0,fp_states.shape[1]), norm_rows
    return names,torch.stack(rows,0),norm_rows


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--workspace",required=True); ap.add_argument("--target-id"); ap.add_argument("--target-map"); ap.add_argument("--target-index",type=int)
    ap.add_argument("--input-root"); ap.add_argument("--output-root"); ap.add_argument("--technical-smoke",action="store_true"); ap.add_argument("--smoke-ranks",default="1,2,4,8"); ap.add_argument("--row-batch",type=int,default=2); ap.add_argument("--method-batch",type=int,default=8)
    args=ap.parse_args(); ws=Path(args.workspace).resolve(); reg=load_json(ws/"registry"/"phase1_mechanism_pipeline_registry_v1.json"); contract=load_json(ws/"protocol"/"phase1_mechanism_contract_v1.json"); scoring=load_json(ws/"protocol"/"evaluation_scoring_v1.json")
    target=load_target(reg,args.target_id,args.target_map,args.target_index); root=Path(args.input_root).resolve() if args.input_root else ws/"outputs"/"phase1_mechanism_v1"; outroot=Path(args.output_root).resolve() if args.output_root else ws/"outputs"/"phase1_mechanism_v1"
    fp_tid=f"fp__{target['model_tag']}"; q_tid=f"q__{target['condition_id']}"; fp_collect=root/"collection"/fp_tid; q_collect=root/"collection"/q_tid; fp_basis=root/"basis"/fp_tid; q_basis=root/"basis"/q_tid
    for p in (fp_collect/"manifest.json",q_collect/"manifest.json",fp_basis/"manifest.json",q_basis/"manifest.json"):
        if load_json(p)["status"]!="PASS": raise RuntimeError(f"prerequisite not PASS: {p}")
    out=outroot/"causal"/target["condition_id"]/f"layer_{target['layer']}"; manifest_path=out/"manifest.json"
    if manifest_path.is_file():
        old=load_json(manifest_path)
        if old.get("status")=="PASS" and old.get("semantic_hash")==target["semantic_hash"] and bool(old.get("technical_smoke"))==bool(args.technical_smoke): print("CAUSAL_REUSE_PASS=true",target["target_id"]); return
        raise RuntimeError(f"Existing non-reusable causal artifact: {manifest_path}")
    fp_bases=torch.load(fp_basis/"bases.pt",map_location="cpu",weights_only=False); q_bases=torch.load(q_basis/"bases.pt",map_location="cpu",weights_only=False); layer=int(target["layer"])
    fold_ranks=[int(fp_bases["layers"][str(layer)][str(f)]["shared_k"]) for f in range(5)]
    full_rank_grid=[int(x) for x in contract["E5"]["rank_grid"]]
    rank_grid=[int(x) for x in args.smoke_ranks.split(",") if x] if args.technical_smoke else full_rank_grid
    rank_plan=choose_rank_plan(rank_grid,fold_ranks)
    if args.technical_smoke:
        e6_requested=[4,8]
    else:
        e6_requested=sorted(set([int(contract["E6"]["primary_q_rank"]),int(contract["E6"]["primary_joint_rank"])]))
    e6_available=[r for r in e6_requested if r<=rank_plan["min_shared_rank_across_folds"]]
    fp,q,tok,m,c=load_models(reg,target); label_ids=validate_label_ids(tok,m); pad_id=int(tok.pad_token_id); task_manifests={}
    try:
      with torch.inference_mode():
        for task_entry in reg["tasks"]:
            task=task_entry["task"]; rows=read_jsonl(Path(task_entry["data_path"])); fcm=load_json(fp_collect/"manifest.json"); qcm=load_json(q_collect/"manifest.json"); fbeh=read_jsonl(fp_collect/task/"behavior.jsonl"); qbeh=read_jsonl(q_collect/task/"behavior.jsonl"); fh=torch.load(fp_collect/task/"hidden.pt",map_location="cpu",weights_only=False); qh=torch.load(q_collect/task/"hidden.pt",map_location="cpu",weights_only=False)
            # Smoke collections use a deterministic subset; use stored row IDs as authoritative order.
            if args.technical_smoke:
                rowmap={r["id"]:r for r in rows}; rows=[rowmap[rid] for rid in fh["row_ids"]]
            if fh["row_ids"]!=qh["row_ids"] or [r["id"] for r in rows]!=fh["row_ids"]: raise RuntimeError(f"row alignment mismatch {task}")
            if [int(x) for x in fh["fold_ids"]] != [int(x) for x in qh["fold_ids"]]: raise RuntimeError(f"fold alignment mismatch {task}")
            if len(fbeh)!=len(rows) or len(qbeh)!=len(rows): raise RuntimeError(f"behavior length mismatch {task}")
            fp_pred=np.asarray([int(x["pred_idx"]) for x in fbeh],dtype=np.int16); q_pred=np.asarray([int(x["pred_idx"]) for x in qbeh],dtype=np.int16); flips=fp_pred!=q_pred; fold_ids=[int(x) for x in fh["fold_ids"]]; option_counts=[len(r["options"]) for r in rows]; prompts=[build_prompt(r,scoring) for r in rows]; token_lists=[tok(p,add_special_tokens=False).input_ids for p in prompts]
            fps=fh["states"][layer].float(); qs=qh["states"][layer].float(); n=len(rows)
            main_q=torch.full((n,len(MAIN_METHODS)),-1,dtype=torch.int16); main_f=torch.full_like(main_q,-1); main_norm=[]; residual_norm=[]
            rb=max(1,args.row_batch)
            for st in range(0,n,rb):
                en=min(n,st+rb); patch,sn,rn=main_patch_tensor(fps[st:en],qs[st:en],fold_ids[st:en],fp_bases,q_bases,layer); pq,_=run_patch_grid(q,token_lists[st:en],option_counts[st:en],label_ids,layer,patch,list(MAIN_METHODS),pad_id,args.method_batch); pf,_=run_patch_grid(fp,token_lists[st:en],option_counts[st:en],label_ids,layer,-patch,list(MAIN_METHODS),pad_id,args.method_batch); main_q[st:en]=pq; main_f[st:en]=pf; main_norm.extend(sn); residual_norm.extend(rn)
                if st%max(rb*20,1)==0 or en==n: print(json.dumps({"event":"causal_main","condition":target["condition_id"],"layer":layer,"task":task,"completed":en,"total":n}),flush=True)
            flip_idx=np.nonzero(flips)[0].astype(np.int64); e5_names=[]; e5_q=torch.empty((len(flip_idx),0),dtype=torch.int16); e5_f=torch.empty_like(e5_q); e6_names=[]; e6_q=torch.empty((len(flip_idx),0),dtype=torch.int16); e6_f=torch.empty_like(e6_q); e6_norms=[]
            if len(flip_idx):
                e5_names,e5_patches=e5_patch_tensor(fps[flip_idx],qs[flip_idx],[fold_ids[i] for i in flip_idx],fp_bases,layer,rank_plan["tested_grid_ranks"],rank_plan.get("full_equivalent_grid_rank")); e5_q=torch.full((len(flip_idx),len(e5_names)),-1,dtype=torch.int16); e5_f=torch.full_like(e5_q,-1)
                for st in range(0,len(flip_idx),rb):
                    en=min(len(flip_idx),st+rb); idx=flip_idx[st:en]; pq,_=run_patch_grid(q,[token_lists[i] for i in idx],[option_counts[i] for i in idx],label_ids,layer,e5_patches[st:en],e5_names,pad_id,args.method_batch); pf,_=run_patch_grid(fp,[token_lists[i] for i in idx],[option_counts[i] for i in idx],label_ids,layer,-e5_patches[st:en],e5_names,pad_id,args.method_batch); e5_q[st:en]=pq; e5_f[st:en]=pf
                e6_names,e6_patches,e6_norms=e6_patch_tensor(fps[flip_idx],qs[flip_idx],[fold_ids[i] for i in flip_idx],fp_bases,layer,e6_available); e6_q=torch.full((len(flip_idx),len(e6_names)),-1,dtype=torch.int16); e6_f=torch.full_like(e6_q,-1)
                if e6_names:
                  for st in range(0,len(flip_idx),rb):
                    en=min(len(flip_idx),st+rb); idx=flip_idx[st:en]; pq,_=run_patch_grid(q,[token_lists[i] for i in idx],[option_counts[i] for i in idx],label_ids,layer,e6_patches[st:en],e6_names,pad_id,args.method_batch); pf,_=run_patch_grid(fp,[token_lists[i] for i in idx],[option_counts[i] for i in idx],label_ids,layer,-e6_patches[st:en],e6_names,pad_id,args.method_batch); e6_q[st:en]=pq; e6_f[st:en]=pf
            payload={"format":"cfv1_unified_causal_E3_E6_v1","condition_id":target["condition_id"],"model_tag":target["model_tag"],"task":task,"layer":layer,"row_ids":[r["id"] for r in rows],"fold_ids":fold_ids,"fp_pred":torch.from_numpy(fp_pred),"q_pred":torch.from_numpy(q_pred),"gold_idx":torch.tensor([int(r["gold_idx"]) for r in rows],dtype=torch.int16),"main_method_names":list(MAIN_METHODS),"main_q_pred":main_q,"main_fp_pred":main_f,"shared_norm":torch.tensor(main_norm),"full_residual_norm":torch.tensor(residual_norm),"flip_row_indices":torch.from_numpy(flip_idx),"e5_method_names":e5_names,"e5_q_pred":e5_q,"e5_fp_pred":e5_f,"e5_rank_plan":rank_plan,"e6_requested_ranks":e6_requested,"e6_available_ranks":e6_available,"e6_method_names":e6_names,"e6_q_pred":e6_q,"e6_fp_pred":e6_f,"e6_norms":e6_norms}
            td=out/task; atomic_torch_save(td/"causal.pt",payload); task_manifests[task]={"rows":n,"natural_flips":int(flips.sum()),"causal_path":str(td/"causal.pt"),"causal_sha256":sha256_file(td/"causal.pt")}; gc.collect(); torch.cuda.empty_cache()
    finally:
      free_model(q); free_model(fp)
    manifest={"status":"PASS","artifact_type":"causal_E3_E6","target_id":target["target_id"],"condition_id":target["condition_id"],"model_tag":target["model_tag"],"layer":layer,"semantic_hash":target["semantic_hash"],"semantic_identity":target["semantic_identity"],"technical_smoke":bool(args.technical_smoke),"fp_shared_rank_by_fold":fold_ranks,"e5_rank_plan":rank_plan,"e6_requested_ranks":e6_requested,"e6_available_ranks":e6_available,"tasks":task_manifests,"source_code_sha256":source_sha(),"slurm_job_id":os.environ.get("SLURM_JOB_ID"),"slurm_array_task_id":os.environ.get("SLURM_ARRAY_TASK_ID"),"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    atomic_json(manifest_path,manifest); print("CAUSAL_E3_E6_PASS=true",target["target_id"],"rank_plan=",rank_plan,"e6_available=",e6_available)

if __name__=="__main__": main()
