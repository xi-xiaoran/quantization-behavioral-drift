#!/usr/bin/env python3
from __future__ import annotations

import torch

from ov_common import (
    AMBIENT_RANDOM_SEEDS,
    CAP48_RANK_GRID,
    MAIN_METHODS,
    NEC_RANKS,
    RAND_RANKS,
    RANK_GRID,
    SCIENCE_MAIN_METHODS,
    SEED,
    TASKS,
    analysis_fold,
    choose_available,
    random_orthonormal_basis,
    o1_full_vocab_top1,
    run_full_vocab_patch_grid,
    run_o1_aligned_patch_subset,
    stratified_limit_indices,
)
from ov_causal import build_B, build_e5, build_e6, build_main
from ov_a_causal import build as build_A, fold_geometry_meta, make_plan, planned_method_names
from ov_summarize import effective_rank, hierarchical


def main() -> None:
    torch.manual_seed(7)
    d, k = 48, 20
    B = torch.linalg.qr(torch.randn(d, k), mode='reduced').Q.float()
    Bq = torch.linalg.qr(torch.randn(d, k), mode='reduced').Q.float()
    delta = torch.randn(d)

    ambient = {}
    for seed in AMBIENT_RANDOM_SEEDS:
        use_complement = k > d // 2
        qdim = d - k if use_complement else k
        ambient[str(seed)] = {
            'use_complement': use_complement,
            'basis': random_orthonormal_basis(d, qdim, SEED + 3 * 100000 + seed),
            'target_rank': k,
            'stored_rank': qdim,
        }
    p, _, _ = build_main(delta, B, Bq, ambient)
    assert p.shape == (len(MAIN_METHODS), d)
    assert torch.equal(p[0], torch.zeros_like(delta))
    assert MAIN_METHODS[1:] == SCIENCE_MAIN_METHODS

    plan = {
        'uncapped_rank_by_fold': [k] * 5,
        'cap48_rank_by_fold': [k] * 5,
        'e5_prefix': choose_available(RANK_GRID, [k] * 5),
        'e5_random': choose_available(RAND_RANKS, [k] * 5),
        'e6': choose_available(NEC_RANKS, [k] * 5),
        'B_prefix': choose_available(CAP48_RANK_GRID, [k] * 5),
    }
    rot = {}
    n5, p5 = build_e5(delta, 0, B, 3, plan, rot)
    n6, p6, _ = build_e6(delta, 0, B, 3, plan, rot)
    nb, pb = build_B(delta, B, plan)
    assert p5.shape[0] == len(n5) and n5[-1] == 'full_shared'
    assert p6.shape[0] == len(n6)
    assert pb.shape[0] == len(nb) and nb[-1] == 'cap48_full_shared'

    F = torch.linalg.qr(torch.randn(d, 36), mode='reduced').Q.float()
    shared = {'layers': {'3': {str(f): {'uncapped': {'shared_k': k}} for f in range(5)}}}
    fisher = {'layers': {'3': {str(f): {'fisher95_rank': 36} for f in range(5)}}}
    aplan = make_plan(shared, fisher, 3)
    geom = fold_geometry_meta(B, F, aplan)
    na, pa, _ = build_A(delta, B, F, aplan, geom)
    assert na == planned_method_names(aplan)
    assert pa.shape == (len(na), d)

    # Source grouping: multiple token-decision rows from one GSM problem must
    # inherit the same downstream analysis fold.
    f0 = analysis_fold('gsm8k', 'test_0001')
    assert all(analysis_fold('gsm8k', 'test_0001') == f0 for _ in range(4))
    assert len(TASKS) == 3

    # Smoke selection must cover every available fold before reusing a fold.
    folds = [0,0,1,1,2,2,3,3,4,4]
    pick = stratified_limit_indices(list(range(10)), folds, 5).tolist()
    assert {folds[i] for i in pick} == {0,1,2,3,4}, pick

    # Exact O1 decision-operator regression: argmax and topk(k=2) have
    # different tie-breaking in PyTorch, so causal replay must not substitute
    # argmax for the frozen O1 top-1 definition.  Also exercise the float32
    # cast explicitly.
    tied=torch.zeros((1,10),dtype=torch.float16)
    o1_tie=o1_full_vocab_top1(tied)
    direct_topk=torch.topk(tied.float(),k=2,dim=-1).indices[:,0]
    assert torch.equal(o1_tie,direct_topk),(o1_tie,direct_topk)
    assert int(torch.argmax(tied,dim=-1)[0]) != int(o1_tie[0]), (torch.argmax(tied,dim=-1),o1_tie)

    # Exercise the exact causal pre-hook protocol on CPU with both positional
    # and keyword hidden-state calling conventions. A zero patch must be an
    # exact semantic no-op and a nonzero patch must preserve grid shapes.
    class TinyBlock(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states + 0.01

    class TinyPipe:
        @staticmethod
        def get_transformer_layers(model):
            return model.layers

    class TinyModel(torch.nn.Module):
        def __init__(self, keyword=False):
            super().__init__(); self.emb=torch.nn.Embedding(32,8); self.layers=torch.nn.ModuleList([TinyBlock()]); self.head=torch.nn.Linear(8,32,bias=False); self.keyword=keyword
        def forward(self,input_ids,attention_mask=None,use_cache=False,output_hidden_states=False,return_dict=True):
            x=self.emb(input_ids)
            x=self.layers[0](hidden_states=x) if self.keyword else self.layers[0](x)
            return type('Out',(),{'logits':self.head(x)})()

    toks=[[1,2,3],[4,5]]
    for keyword in [False,True]:
        tm=TinyModel(keyword=keyword).eval()
        z=torch.zeros((2,1,8),dtype=torch.float32)
        got=run_full_vocab_patch_grid(tm,TinyPipe(),toks,0,z,0,1)[:,0]
        ids=torch.tensor([[1,2,3],[4,5,0]])
        mask=torch.tensor([[1,1,1],[1,1,0]])
        with torch.inference_mode(): base=tm(input_ids=ids,attention_mask=mask).logits
        selected_logits=torch.stack([base[0,2],base[1,1]],dim=0)
        exp=o1_full_vocab_top1(selected_logits).to(torch.int32)
        assert torch.equal(got,exp),(keyword,got,exp)
        pgrid=torch.randn((2,3,8))*0.01
        out=run_full_vocab_patch_grid(tm,TinyPipe(),toks,0,pgrid,0,1)
        assert out.shape==(2,3)

        # r5 invariant: if only one row receives a nonzero patch, a zero-patch
        # companion row must retain the exact no-hook baseline prediction. This
        # specifically guards against whole-tensor clone/replacement effects.
        mixed=torch.zeros((2,1,8),dtype=torch.float32)
        mixed[0,0]=torch.randn(8)*0.01
        mout=run_full_vocab_patch_grid(tm,TinyPipe(),toks,0,mixed,0,1)[:,0]
        assert int(mout[1])==int(exp[1]),(keyword,mout,exp)

    # Sparse causal rows must be evaluated in their original formal-collection
    # batch blocks, not compacted into a new subset batch.  Compare the helper
    # against an explicit block replay and verify caller order is preserved.
    long_toks=[[1,2],[3,4,5],[6],[7,8,9,10],[11,12,13],[14],[15,16],[17,18,19],
               [20,21,22,23],[24,25],[26,27,28]]
    tm=TinyModel(keyword=False).eval()
    selected=[9,1,6]  # deliberately unsorted, spanning two O1 blocks for bs=8
    pp=torch.randn((len(selected),2,8))*0.01
    aligned=run_o1_aligned_patch_subset(tm,TinyPipe(),long_toks,selected,0,pp,0,8,1)
    explicit=torch.empty_like(aligned)
    for start in [0,8]:
        stop=min(len(long_toks),start+8); members=[(j,g) for j,g in enumerate(selected) if start<=g<stop]
        full=torch.zeros((stop-start,2,8))
        for j,g in members: full[g-start]=pp[j]
        got=run_full_vocab_patch_grid(tm,TinyPipe(),long_toks[start:stop],0,full,0,1)
        for j,g in members: explicit[j]=got[g-start]
    assert torch.equal(aligned,explicit),(aligned,explicit)

    # Aggregation semantics: equal task within condition, calibration average
    # within model, then model-level mean. Also distinguish a tested numeric
    # effective rank from a threshold reached only by the full shared basis.
    rows=[]
    for cal,vals in [('c4',[1.0,3.0]),('wiki',[5.0,7.0])]:
        for task,val in zip(['a','b'],vals):
            rows.append({'quantizer':'gptq','model_tag':'m1','condition_id':cal,'calibration_source':cal,'task':task,'depth_index':2,'method':'x','metric':val})
    for task,val in zip(['a','b'],[9.0,11.0]):
        rows.append({'quantizer':'gptq','model_tag':'m2','condition_id':'r','calibration_source':'r','task':task,'depth_index':2,'method':'x','metric':val})
    h=hierarchical(rows,'metric',method='x',depth=2,qz='gptq')['gptq']
    assert h['model_map']=={'m1':4.0,'m2':10.0} and h['mean']==7.0,h
    assert effective_rank({'prefix_r1':0.2,'prefix_r2':0.95},1.0,0.9)==2
    assert effective_rank({'prefix_r1':0.2},1.0,0.9)=='FULL_ONLY'

    print('OPEN_VOCAB_MECHANISM_SELFTEST_PASS=true')


if __name__ == '__main__':
    main()
