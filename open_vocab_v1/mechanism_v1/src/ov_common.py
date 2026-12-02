#!/usr/bin/env python3
from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path('/path/to/root')
WS = ROOT / 'workspace'
OV = WS / 'open_vocab_v1'
MECH = OV / 'mechanism_v1'

DATASET_CONTRACT = OV / 'protocol/OPEN_VOCAB_DATASET_CONTRACT_v1.json'
COLLECTION_REGISTRY = OV / 'registry/OPEN_VOCAB_COLLECTION_REGISTRY_v1.json'
O1_AUDIT = OV / 'audits/O1_COLLECTION_ZERO_GAP_AUDIT_FINAL.json'
MECH_REGISTRY = MECH / 'registry/OPEN_VOCAB_MECHANISM_REGISTRY_v1.json'
MECH_CONTRACT = MECH / 'protocol/OPEN_VOCAB_MECHANISM_CONTRACT_v1.json'
CODE_MANIFEST = MECH / 'protocol/CODE_SHA256_v1.json'
RUNTIME_SOURCE_PROVENANCE = MECH / 'protocol/RUNTIME_SOURCE_PROVENANCE_v1.json'
UPSTREAM_COLLECTION_INTEGRITY = MECH / 'protocol/UPSTREAM_COLLECTION_INTEGRITY_v1.json'

DATASET_SHA = '660ef18256b5c00563317c9f25a28bc723b52cb3bfdee18bddd4fa83d7c02735'
O1_AUDIT_SHA = 'f9f53c4320ec75134015e7b15edea5e7c898b7ec0704a81e2d99fc73ca761f7b'
SEED = 4242
TASKS = ('lambada', 'triviaqa', 'gsm8k')
RANK_GRID = (1,2,4,8,16,32,48,64,96,128,256,512,1024,2048,3072,4096,5120)
CAP48_RANK_GRID = (1,2,4,8,16,32,48)
RAND_RANKS = (8,16,32)
NEC_RANKS = (16,32,64)
AMBIENT_RANDOM_SEEDS = (11,23,47)
WITHIN_SHARED_RANDOM_SEEDS = (101,211,307)
SCIENCE_MAIN_METHODS = ('shared','complement','qshared','random11','random23','random47','full_residual')
MAIN_METHODS = ('__zero__',) + SCIENCE_MAIN_METHODS

REGISTRY_PATHS = {
    'gptq': WS / 'registry/phase1_mechanism_pipeline_registry_v1.json',
    'awq': WS / 'awq_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json',
    'rtn': WS / 'rtn_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json',
}
SOURCE_DIRS = {
    'gptq': WS / 'src',
    'awq': WS / 'src/awq_w4_v1',
    'rtn': WS / 'src/rtn_w4_formal_v1',
}


def load_json(path: Path | str) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(path: Path | str, obj: Any) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, p)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    out=[]
    with open(path, 'r', encoding='utf-8') as f:
        for i,line in enumerate(f,1):
            if not line.strip():
                raise RuntimeError(f'{path}: blank line {i}')
            out.append(json.loads(line))
    return out


def save_jsonl(path: Path | str, rows: list[dict[str, Any]]) -> None:
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n')
    os.replace(tmp,p)


def save_torch(path: Path | str, obj: Any) -> None:
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    torch.save(obj,tmp); os.replace(tmp,p)


def sha256_file(path: Path | str, block: int = 1<<20) -> str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(block),b''):
            h.update(b)
    return h.hexdigest()


def stable_hash(text: str, seed: int = SEED) -> int:
    return int(hashlib.sha256(f'{seed}|{text}'.encode()).hexdigest()[:16],16)


def analysis_fold(dataset: str, source_id: str, seed: int = SEED, n_folds: int = 5) -> int:
    # IMPORTANT: grouped by source example, not token-decision row.
    return stable_hash(f'{dataset}|{source_id}',seed) % n_folds


def mechanism_registry() -> dict[str,Any]:
    return load_json(MECH_REGISTRY)


def mechanism_contract() -> dict[str,Any]:
    return load_json(MECH_CONTRACT)


def code_manifest_sha() -> str:
    if not CODE_MANIFEST.is_file():
        raise RuntimeError(f'missing frozen code manifest: {CODE_MANIFEST}')
    return sha256_file(CODE_MANIFEST)


def frozen_provenance_shas() -> dict[str,str]:
    for p in (RUNTIME_SOURCE_PROVENANCE, UPSTREAM_COLLECTION_INTEGRITY):
        if not p.is_file():
            raise RuntimeError(f'missing frozen provenance artifact: {p}')
    return {
        'runtime_source_provenance_sha256': sha256_file(RUNTIME_SOURCE_PROVENANCE),
        'upstream_collection_integrity_sha256': sha256_file(UPSTREAM_COLLECTION_INTEGRITY),
    }


def collection_target(target_id: str) -> dict[str,Any]:
    reg=load_json(COLLECTION_REGISTRY)
    hits=[x for x in reg['targets'] if x['target_id']==target_id]
    if len(hits)!=1: raise RuntimeError(f'collection target not unique: {target_id}')
    return hits[0]


def paired_fp_target(model_tag: str) -> str:
    return f'fp__{model_tag}'


def collection_root(target_id: str) -> Path:
    return OV / 'collection/formal' / target_id


def load_collection(target_id: str, task: str) -> dict[str,Any]:
    mp=collection_root(target_id)/'manifest.json'
    m=load_json(mp)
    if m.get('status')!='PASS': raise RuntimeError(f'collection not PASS: {target_id}')
    p=collection_root(target_id)/task/'collection.pt'
    return torch.load(p,map_location='cpu',weights_only=False)


def fold_map_path(task: str) -> Path:
    return MECH / 'protocol/folds' / f'{task}.jsonl'


def load_fold_map(task: str) -> dict[str,int]:
    rows=read_jsonl(fold_map_path(task))
    return {r['id']:int(r['analysis_fold']) for r in rows}


def aligned_folds(task: str, row_ids: list[str]) -> list[int]:
    m=load_fold_map(task)
    try:
        return [m[r] for r in row_ids]
    except KeyError as e:
        raise RuntimeError(f'missing analysis fold {task}: {e}')


def token_cache_path(model_tag: str, task: str) -> Path:
    return MECH / 'protocol/token_cache' / model_tag / f'{task}.pt'


def load_token_cache(model_tag: str, task: str) -> dict[str,Any]:
    return torch.load(token_cache_path(model_tag,task),map_location='cpu',weights_only=False)


def get_quant_registry(quantizer: str) -> dict[str,Any]:
    return load_json(REGISTRY_PATHS[quantizer])


def load_quant_modules(quantizer: str):
    # One quantizer per worker process; module-cache ambiguity is therefore forbidden by design.
    src=str(SOURCE_DIRS[quantizer])
    if src not in sys.path: sys.path.insert(0,src)
    causal=importlib.import_module('cfv1_causal')
    pipe=importlib.import_module('cfv1_pipeline_common')
    return causal,pipe


def get_causal_target(reg: dict[str,Any], condition_id: str, layer: int) -> dict[str,Any]:
    hits=[x for x in reg['causal_targets'] if x['condition_id']==condition_id and int(x['layer'])==int(layer)]
    if len(hits)!=1: raise RuntimeError(f'causal target not unique: {condition_id} layer={layer} n={len(hits)}')
    return hits[0]


def pad_batch(token_lists: list[list[int]], pad_id: int, device: torch.device):
    b=len(token_lists); ml=max(len(x) for x in token_lists)
    ids=torch.full((b,ml),int(pad_id),dtype=torch.long,device=device)
    mask=torch.zeros((b,ml),dtype=torch.long,device=device)
    pos=torch.empty((b,),dtype=torch.long,device=device)
    for i,x in enumerate(token_lists):
        n=len(x); ids[i,:n]=torch.tensor(x,dtype=torch.long,device=device); mask[i,:n]=1; pos[i]=n-1
    return ids,mask,pos


def projection(x: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    if B.numel()==0 or B.shape[1]==0: return torch.zeros_like(x)
    B=B.to(dtype=torch.float32,device=x.device)
    xf=x.float()
    if xf.ndim==1: return B @ (B.T @ xf)
    return (xf @ B) @ B.T


def match_norm(x: torch.Tensor, target_norm: float, eps: float=1e-12) -> torch.Tensor:
    n=float(x.float().norm())
    if n<=eps or target_norm<=eps: return torch.zeros_like(x)
    return x * (float(target_norm)/n)


def random_rotation(k: int, seed: int) -> torch.Tensor:
    if k<=0: return torch.empty(0,0,dtype=torch.float32)
    g=torch.Generator(device='cpu'); g.manual_seed(int(seed))
    q,r=torch.linalg.qr(torch.randn((k,k),generator=g,dtype=torch.float64))
    signs=torch.sign(torch.diag(r)); signs[signs==0]=1
    return (q*signs.unsqueeze(0)).float().contiguous()


def random_subspace_coeff(k: int, r: int, seed: int) -> torch.Tensor:
    # Haar-distributed r-dimensional subspace inside R^k without constructing
    # an unnecessary full k x k rotation. Same scientific control, cheaper at
    # large uncapped K.
    if r<=0 or k<=0 or r>k: raise ValueError(f'invalid random subspace k={k} r={r}')
    g=torch.Generator(device='cpu'); g.manual_seed(int(seed))
    q,rr=torch.linalg.qr(torch.randn((k,r),generator=g,dtype=torch.float64),mode='reduced')
    signs=torch.sign(torch.diag(rr)); signs[signs==0]=1
    return (q*signs.unsqueeze(0)).float().contiguous()


def random_orthonormal_basis(d: int, k: int, seed: int) -> torch.Tensor:
    if k<=0:return torch.empty(d,0,dtype=torch.float32)
    g=torch.Generator(device='cpu'); g.manual_seed(int(seed))
    q,_=torch.linalg.qr(torch.randn((d,k),generator=g,dtype=torch.float64),mode='reduced')
    return q.float().contiguous()


def projector_overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel()==0 or b.numel()==0 or a.shape[1]==0 or b.shape[1]==0:return 0.0
    return float((a.float().T@b.float()).square().sum()/min(a.shape[1],b.shape[1]))


def gpu_name() -> str|None:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def free_model(model) -> None:
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def o1_full_vocab_top1(logits: torch.Tensor) -> torch.Tensor:
    """Exact O1 behavioral decision operator.

    O1 formal collection first cast selected full-vocabulary logits to float32,
    then called ``torch.topk(..., k=2)`` and used the first returned index as
    the top-1 prediction.  ``torch.argmax`` is NOT an interchangeable replay
    operator: tie-breaking differs, and operating in the model output dtype
    can also change near-tied decisions.  Every causal/A replay therefore uses
    this helper verbatim.
    """
    if logits.ndim < 1 or logits.shape[-1] < 2:
        raise RuntimeError(f'full-vocabulary logits must have >=2 classes, got {tuple(logits.shape)}')
    return torch.topk(logits.float(), k=2, dim=-1).indices[..., 0]


def run_full_vocab_patch_grid(model, pipe, token_lists, layer: int, patches: torch.Tensor, pad_id: int, method_batch: int=1):
    # patches [B,M,d] on CPU. Exact full-vocabulary top-1, no generation processors.
    #
    # IMPORTANT NUMERICAL SEMANTICS (r6): replay must match BOTH the O1 batch/
    # patch execution path and the exact O1 behavioral decision operator.  O1
    # casts selected logits to float32 and uses torch.topk(k=2).indices[:,0];
    # torch.argmax is not equivalent under exact ties and can differ when run
    # directly on bf16/fp16 logits.  r3-r5 baseline mismatches were therefore
    # a decision-operator replay bug, not evidence that zero patches changed
    # model behavior.  In addition, the r4 smoke showed that even when
    # O1 batch composition was reconstructed exactly, a pre-hook that cloned the
    # whole residual tensor could move a near-tied full-vocabulary argmax under
    # an exact zero patch.  Therefore:
    #   1) an all-zero method is executed with NO hook at all;
    #   2) a nonzero method mutates only the selected residual positions in
    #      place, preserving the original tensor identity/layout; and
    #   3) zero-patch companion rows in a mixed O1 block are never written.
    # This keeps the engineering no-op genuinely identical to the unpatched
    # forward while retaining the intended additive residual intervention.
    B,M,_=patches.shape
    device=next((p.device for p in model.parameters() if p.device.type!='meta'),torch.device('cuda:0'))
    base_ids,base_mask,base_pos=pad_batch(token_lists,pad_id,device)
    pred=torch.empty((B,M),dtype=torch.int32)
    block=pipe.get_transformer_layers(model)[layer]
    for j in range(0,M,method_batch):
        en=min(M,j+method_batch); mb=en-j
        ids=base_ids[:,None,:].expand(B,mb,base_ids.shape[1]).reshape(B*mb,-1).contiguous()
        mask=base_mask[:,None,:].expand(B,mb,base_mask.shape[1]).reshape(B*mb,-1).contiguous()
        pos=base_pos[:,None].expand(B,mb).reshape(-1).contiguous()
        patch=patches[:,j:en,:].reshape(B*mb,-1).contiguous()
        ar=torch.arange(B*mb,device=device)
        active_cpu=torch.any(patch != 0,dim=1)
        has_active=bool(active_cpu.any().item())

        if not has_active:
            # True no-op path: do not even register a hook.  This is the exact
            # baseline replay used by the hard zero-patch identity gate.
            with torch.inference_mode():
                out=model(input_ids=ids,attention_mask=mask,use_cache=False,output_hidden_states=False,return_dict=True)
                pr=o1_full_vocab_top1(out.logits[ar,pos,:]).reshape(B,mb)
                pred[:,j:en]=pr.detach().cpu().to(torch.int32)
        else:
            active_local=torch.nonzero(active_cpu,as_tuple=False).flatten()
            active_ar=active_local.to(device=device,dtype=torch.long)
            active_patch=patch.index_select(0,active_local)

            def hook(_module, hook_args, hook_kwargs):
                # Do not clone the full hidden state: cloning was the remaining
                # source of no-op numerical drift in r4.  Modify only rows with
                # genuinely nonzero patches.  Advanced-index assignment writes
                # back to the original residual tensor while leaving companion
                # rows byte-for-byte untouched.
                if hook_args:
                    x=hook_args[0]
                else:
                    x=hook_kwargs['hidden_states']
                ai=active_ar
                ap=pos.index_select(0,ai)
                cur=x[ai,ap,:]
                x[ai,ap,:]=cur+active_patch.to(device=x.device,dtype=x.dtype)
                return None

            h=block.register_forward_pre_hook(hook,with_kwargs=True)
            try:
                with torch.inference_mode():
                    out=model(input_ids=ids,attention_mask=mask,use_cache=False,output_hidden_states=False,return_dict=True)
                    pr=o1_full_vocab_top1(out.logits[ar,pos,:]).reshape(B,mb)
                    pred[:,j:en]=pr.detach().cpu().to(torch.int32)
            finally:
                h.remove()

        del ids,mask,pos,patch,out
    return pred


def run_o1_aligned_patch_subset(model, pipe, token_lists, global_indices, layer: int,
                                patches: torch.Tensor, pad_id: int,
                                source_batch_size: int=8, method_batch: int=1):
    """Replay a selected row subset inside the *original O1 batch blocks*.

    O1 formal collection used contiguous source-order batches of size 8.  A
    sparse causal subset (smoke rows or natural flips) must therefore not be
    compacted into a new batch, because padding/attention kernel numerics can
    change a near-tied full-vocabulary argmax even for an exact zero patch.

    For each selected row, this function reconstructs its original contiguous
    O1 block, inserts zero patches for unselected companion rows, applies the
    requested patches only to selected rows, and returns predictions in the
    caller's selected-row order.  Thus batch size, padding length, and companion
    examples match O1 exactly while intervention semantics remain row-local.
    """
    idx=[int(i) for i in global_indices]
    if patches.ndim!=3:
        raise RuntimeError(f'patch tensor must be [S,M,d], got {tuple(patches.shape)}')
    if len(idx)!=int(patches.shape[0]):
        raise RuntimeError(f'selected-index/patch row mismatch: {len(idx)} vs {patches.shape[0]}')
    if len(idx)==0:
        return torch.empty((0,int(patches.shape[1])),dtype=torch.int32)
    if len(set(idx))!=len(idx):
        raise RuntimeError('selected causal indices must be unique')
    n=len(token_lists); bs=max(1,int(source_batch_size)); M=int(patches.shape[1]); d=int(patches.shape[2])
    if any(i<0 or i>=n for i in idx):
        raise RuntimeError(f'selected causal index out of range for n={n}')

    # Map each original O1 block to selected rows in that block.  Preserve the
    # caller's row order in the returned tensor even if indices are unsorted.
    blocks={}
    for out_pos,g in enumerate(idx):
        start=(g//bs)*bs
        blocks.setdefault(start,[]).append((out_pos,g))

    out=torch.full((len(idx),M),-1,dtype=torch.int32)
    for start in sorted(blocks):
        stop=min(n,start+bs)
        full_idx=list(range(start,stop))
        full_patch=torch.zeros((len(full_idx),M,d),dtype=patches.dtype)
        for out_pos,g in blocks[start]:
            full_patch[g-start]=patches[out_pos]
        pred=run_full_vocab_patch_grid(
            model,pipe,[token_lists[i] for i in full_idx],layer,full_patch,pad_id,method_batch
        )
        for out_pos,g in blocks[start]:
            out[out_pos]=pred[g-start]
    return out


def source_group_index(task_rows: list[dict[str,Any]]) -> dict[str,list[int]]:
    d={}
    for i,r in enumerate(task_rows): d.setdefault(str(r['source_id']),[]).append(i)
    return d


def select_smoke_indices(row_ids: list[str], folds: list[int], n_per_fold: int=20) -> list[int]:
    out=[]
    for f in range(5):
        xs=[i for i,v in enumerate(folds) if int(v)==f]
        if len(xs)<n_per_fold: raise RuntimeError(f'smoke fold {f} only {len(xs)} rows')
        out.extend(xs[:n_per_fold])
    return sorted(out)


def stratified_limit_indices(indices, folds: list[int], limit: int) -> np.ndarray:
    """Deterministic round-robin fold sampling without the old truncate-last-fold bug.

    Every fold that contains at least one candidate is represented before a
    second candidate is taken from any fold. This is a smoke-only engineering
    selector; full scientific runs always use every natural flip.
    """
    xs=[int(i) for i in indices]
    by=[[i for i in xs if int(folds[i])==f] for f in range(5)]
    ptr=[0]*5; out=[]
    while len(out)<int(limit):
        advanced=False
        for f in range(5):
            if len(out)>=int(limit): break
            if ptr[f]<len(by[f]):
                out.append(by[f][ptr[f]]); ptr[f]+=1; advanced=True
        if not advanced: break
    return np.asarray(sorted(out),dtype=np.int64)


def assert_zero_patch_baseline(model, pipe, token_lists, global_indices, layer: int,
                               pad_id: int, hidden_dim: int, expected_pred,
                               row_batch: int, label: str) -> None:
    """Hard engineering gate for filtered-row causal batches.

    E5/E6/B/A operate only on natural flips, so their batch composition differs
    from O1 collection. Before any nonzero intervention on those rows, verify
    that an identically shaped zero patch reproduces the frozen O1 full-vocab
    argmax for every selected row.
    """
    idx=[int(i) for i in global_indices]
    if not idx: return
    exp=np.asarray(expected_pred,dtype=np.int64)[idx]
    z=torch.zeros((len(idx),1,int(hidden_dim)),dtype=torch.float32)
    got=run_o1_aligned_patch_subset(
        model,pipe,token_lists,idx,layer,z,pad_id,
        source_batch_size=int(row_batch),method_batch=1
    )[:,0].numpy().astype(np.int64)
    bad=np.nonzero(got!=exp)[0]
    if len(bad):
        examples=[{'global_index':idx[int(j)],'expected':int(exp[int(j)]),'got':int(got[int(j)])} for j in bad[:10]]
        raise RuntimeError(f'zero-patch baseline mismatch for filtered rows {label}: {len(bad)}/{len(idx)} examples={examples}')


def choose_available(grid, ranks_by_fold):
    mk=min(int(x) for x in ranks_by_fold)
    return [int(r) for r in grid if int(r)<=mk]


def rate(x: np.ndarray) -> float|None:
    x=np.asarray(x)
    return None if x.size==0 else float(x.mean())
