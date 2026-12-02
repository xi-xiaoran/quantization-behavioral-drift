from pathlib import Path
import torch
import json
import csv
import statistics

ROOT=Path("/path/to/root")
WS=ROOT/"workspace"
NEW=WS/"revision_experiments_v1"
P2=WS/"p2_candidate_interface_v1"
MECH=WS/"open_vocab_v1/mechanism_v1"
MOD=NEW/"09_p2_complete_endpoint"
OUT=MOD/"summary"
OUT.mkdir(parents=True,exist_ok=True)

REG=P2/"registry/P2_FORMAL_REGISTRY_v1.json"

PAIRED=(
    NEW/"07_summary/reviewer_offline_v1/"
    "p2_paired_bidirectional/"
    "P2_PAIRED_BIDIRECTIONAL_FINAL.json"
)

TASKS=["lambada","triviaqa","gsm8k"]
KS=["2","4","16","128","full"]

reg=json.load(open(REG))
paired=json.load(open(PAIRED))

if reg.get("status")!="FROZEN":
    raise RuntimeError("P2 registry not FROZEN")

if paired.get("status")!="PASS":
    raise RuntimeError("existing paired artifact not PASS")

if len(reg["cells"])!=25:
    raise RuntimeError("expected 25 P2 cells")

basis_cache={}

def load_basis(fp_tid):
    if fp_tid not in basis_cache:
        p=MECH/"bases"/"full"/fp_tid/"bases.pt"
        basis_cache[fp_tid]=torch.load(
            p,map_location="cpu",weights_only=False
        )
    return basis_cache[fp_tid]

def mean(xs):
    return sum(xs)/len(xs)

def safe_div(a,b):
    return None if b==0 else a/b

blocks=[]
all_endpoint_ranks=[]

pairing_gates={
    "same_row_ids":True,
    "same_global_indices":True,
    "same_folds":True,
    "same_methods":True,
    "same_candidate_masks":True,
    "same_full_baselines":True,
    "endpoint_rank_matches_fold_basis":True,
    "forward_reverse_endpoint_rank_match":True,
    "forward_reverse_patch_norm_match":True,
}

for idx,c in enumerate(reg["cells"]):
    qz=c["quantizer"]
    cid=c["condition_id"]
    model=c["model_tag"]
    layer=int(c["layer"])
    fp_tid=c["fp_target_id"]

    basis=load_basis(fp_tid)

    for task in TASKS:
        fp=(
            MOD/"forward/full"/qz/cid/
            f"layer_{layer}"/f"{task}.pt"
        )
        rp=(
            MOD/"reverse/full"/qz/cid/
            f"layer_{layer}"/f"{task}.pt"
        )

        if not fp.is_file():
            raise RuntimeError(f"missing forward payload {fp}")
        if not rp.is_file():
            raise RuntimeError(f"missing reverse payload {rp}")

        F=torch.load(fp,map_location="cpu",weights_only=False)
        R=torch.load(rp,map_location="cpu",weights_only=False)

        # ----------------------------------------------------------
        # Strict pairing gates
        # ----------------------------------------------------------
        if F["row_ids"] != R["row_ids"]:
            pairing_gates["same_row_ids"]=False
            raise RuntimeError(f"row_ids mismatch cell={idx} task={task}")

        if not torch.equal(F["global_indices"],R["global_indices"]):
            pairing_gates["same_global_indices"]=False
            raise RuntimeError(
                f"global_indices mismatch cell={idx} task={task}"
            )

        if F["folds"] != R["folds"]:
            pairing_gates["same_folds"]=False
            raise RuntimeError(f"fold mismatch cell={idx} task={task}")

        if F["methods"] != R["methods"]:
            pairing_gates["same_methods"]=False
            raise RuntimeError(f"method mismatch cell={idx} task={task}")

        if F["methods"] != ["zero","endpoint"]:
            raise RuntimeError(
                f"unexpected endpoint methods {F['methods']}"
            )

        if F["candidate_mask_sha256"] != R["candidate_mask_sha256"]:
            pairing_gates["same_candidate_masks"]=False
            raise RuntimeError(
                f"candidate mask mismatch cell={idx} task={task}"
            )

        if not torch.equal(F["fp_full_pred"],R["fp_full_pred"]):
            pairing_gates["same_full_baselines"]=False
            raise RuntimeError(
                f"FP baseline mismatch cell={idx} task={task}"
            )

        if not torch.equal(F["q_full_pred"],R["q_full_pred"]):
            pairing_gates["same_full_baselines"]=False
            raise RuntimeError(
                f"Q baseline mismatch cell={idx} task={task}"
            )

        if F.get("endpoint_policy")!="fold_local_full_uncapped_basis":
            raise RuntimeError("forward endpoint policy mismatch")

        if R.get("endpoint_policy")!="fold_local_full_uncapped_basis":
            raise RuntimeError("reverse endpoint policy mismatch")

        n=len(F["row_ids"])

        if len(F["patch_norms"])!=n or len(R["patch_norms"])!=n:
            raise RuntimeError("patch_norm length mismatch")

        # ----------------------------------------------------------
        # Endpoint rank provenance check, row by row
        # ----------------------------------------------------------
        ranks_this=[]

        for j,fold in enumerate(F["folds"]):
            fold=str(int(fold))

            z=(
                basis["layers"][str(layer)]
                [fold]["uncapped"]
            )

            expected_rank=int(z["basis"].shape[1])

            if int(z["shared_k"])!=expected_rank:
                raise RuntimeError(
                    f"basis shared_k mismatch model={model} "
                    f"layer={layer} fold={fold}"
                )

            fr=int(F["patch_norms"][j]["endpoint_rank"])
            rr=int(R["patch_norms"][j]["endpoint_rank"])

            if fr!=expected_rank or rr!=expected_rank:
                pairing_gates[
                    "endpoint_rank_matches_fold_basis"
                ]=False
                raise RuntimeError(
                    f"endpoint rank mismatch cell={idx} task={task} "
                    f"row={j}: expected={expected_rank} F={fr} R={rr}"
                )

            if fr!=rr:
                pairing_gates[
                    "forward_reverse_endpoint_rank_match"
                ]=False
                raise RuntimeError("F/R endpoint rank mismatch")

            fn=float(F["patch_norms"][j]["endpoint"])
            rn=float(R["patch_norms"][j]["endpoint"])

            # Opposite geometric patches must have the same norm.
            if abs(fn-rn) > 1e-5 * max(1.0,abs(fn),abs(rn)):
                pairing_gates[
                    "forward_reverse_patch_norm_match"
                ]=False
                raise RuntimeError(
                    f"F/R patch norm mismatch cell={idx} "
                    f"task={task} row={j}: {fn} vs {rn}"
                )

            ranks_this.append(expected_rank)
            all_endpoint_ranks.append(expected_rank)

        fp_full=F["fp_full_pred"].to(torch.int64)
        q_full=F["q_full_pred"].to(torch.int64)

        # Formal scientific population: natural FP/Q flips only.
        natural=(fp_full != q_full)

        nflip=int(natural.sum())

        if nflip<=0:
            raise RuntimeError(
                f"zero natural flips cell={idx} task={task}"
            )

        for K in KS:
            PF=F["predictions"][K][:,1].to(torch.int64)
            PR=R["predictions"][K][:,1].to(torch.int64)

            if len(PF)!=n or len(PR)!=n:
                raise RuntimeError("prediction length mismatch")

            f_hit=((PF==fp_full) & natural)
            r_hit=((PR==q_full) & natural)
            bi_hit=(f_hit & r_hit)

            fc=int(f_hit.sum())
            rc=int(r_hit.sum())
            bc=int(bi_hit.sum())

            blocks.append({
                "p2_cell_index":idx,
                "quantizer":qz,
                "condition_id":cid,
                "model_tag":model,
                "task":task,
                "layer":layer,
                "K":K,
                "natural_flip_rows":nflip,
                "forward_hits":fc,
                "reverse_hits":rc,
                "bidirectional_hits":bc,
                "forward_rate":fc/nflip,
                "reverse_rate":rc/nflip,
                "bidirectional_rate":bc/nflip,
                "endpoint_rank_min":min(ranks_this),
                "endpoint_rank_max":max(ranks_this),
            })

# Exactly 25 conditions x 3 tasks x 5 interfaces.
if len(blocks)!=25*3*5:
    raise RuntimeError(
        f"expected 375 block-K rows, got {len(blocks)}"
    )

# ------------------------------------------------------------------
# Block-level CSV
# ------------------------------------------------------------------
block_csv=OUT/"P2_COMPLETE_ENDPOINT_BLOCK_LEVEL.csv"

with block_csv.open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(blocks[0].keys()))
    w.writeheader()
    w.writerows(blocks)

# ------------------------------------------------------------------
# Endpoint aggregate
# ------------------------------------------------------------------
endpoint_summary=[]

for K in KS:
    ss=[r for r in blocks if r["K"]==K]

    if len(ss)!=75:
        raise RuntimeError(f"K={K}: expected 75 blocks")

    rows=sum(r["natural_flip_rows"] for r in ss)
    Fcount=sum(r["forward_hits"] for r in ss)
    Rcount=sum(r["reverse_hits"] for r in ss)
    BIcount=sum(r["bidirectional_hits"] for r in ss)

    endpoint_summary.append({
        "K":K,
        "method":"endpoint",
        "blocks":len(ss),
        "rows":rows,

        "micro_forward_rate":Fcount/rows,
        "micro_reverse_rate":Rcount/rows,
        "micro_bidirectional_rate":BIcount/rows,

        "macro_forward_rate":
            mean([r["forward_rate"] for r in ss]),
        "macro_reverse_rate":
            mean([r["reverse_rate"] for r in ss]),
        "macro_bidirectional_rate":
            mean([r["bidirectional_rate"] for r in ss]),

        "micro_reverse_given_forward":
            safe_div(BIcount,Fcount),

        "micro_forward_given_reverse":
            safe_div(BIcount,Rcount),
    })

# ------------------------------------------------------------------
# Pull canonical r16 / r2048 statistics
# ------------------------------------------------------------------
old={}

for r in paired["aggregate"]:
    K=str(r["K"])
    method=r["method"]

    if K in KS and method in {"r16","r2048"}:
        old[(K,method)]=r

for K in KS:
    for method in ["r16","r2048"]:
        if (K,method) not in old:
            raise RuntimeError(
                f"missing existing paired summary {K}/{method}"
            )

# ------------------------------------------------------------------
# Final reviewer comparison table
# ------------------------------------------------------------------
comparison=[]

for ep in endpoint_summary:
    K=ep["K"]
    r16=old[(K,"r16")]
    r2048=old[(K,"r2048")]

    comparison.append({
        "K":K,

        "r16_macro_forward":r16["macro_forward_rate"],
        "r2048_macro_forward":r2048["macro_forward_rate"],
        "endpoint_macro_forward":ep["macro_forward_rate"],

        "r16_over_endpoint_forward":
            safe_div(
                r16["macro_forward_rate"],
                ep["macro_forward_rate"]
            ),

        "r2048_over_endpoint_forward":
            safe_div(
                r2048["macro_forward_rate"],
                ep["macro_forward_rate"]
            ),

        "r16_macro_reverse":r16["macro_reverse_rate"],
        "r2048_macro_reverse":r2048["macro_reverse_rate"],
        "endpoint_macro_reverse":ep["macro_reverse_rate"],

        "r16_over_endpoint_reverse":
            safe_div(
                r16["macro_reverse_rate"],
                ep["macro_reverse_rate"]
            ),

        "r2048_over_endpoint_reverse":
            safe_div(
                r2048["macro_reverse_rate"],
                ep["macro_reverse_rate"]
            ),

        "r16_macro_bidirectional":
            r16["macro_bidirectional_rate"],

        "r2048_macro_bidirectional":
            r2048["macro_bidirectional_rate"],

        "endpoint_macro_bidirectional":
            ep["macro_bidirectional_rate"],

        "endpoint_micro_forward":
            ep["micro_forward_rate"],

        "endpoint_micro_reverse":
            ep["micro_reverse_rate"],

        "endpoint_micro_bidirectional":
            ep["micro_bidirectional_rate"],

        "endpoint_reverse_given_forward":
            ep["micro_reverse_given_forward"],

        "endpoint_forward_given_reverse":
            ep["micro_forward_given_reverse"],
    })

comparison_csv=OUT/"P2_COMPLETE_ENDPOINT_COMPARISON.csv"

with comparison_csv.open("w",newline="") as f:
    w=csv.DictWriter(
        f,fieldnames=list(comparison[0].keys())
    )
    w.writeheader()
    w.writerows(comparison)

endpoint_csv=OUT/"P2_COMPLETE_ENDPOINT_AGGREGATE.csv"

with endpoint_csv.open("w",newline="") as f:
    w=csv.DictWriter(
        f,fieldnames=list(endpoint_summary[0].keys())
    )
    w.writeheader()
    w.writerows(endpoint_summary)

# ------------------------------------------------------------------
# Final JSON
# ------------------------------------------------------------------
final={
    "status":"PASS",
    "artifact":"P2_COMPLETE_ENDPOINT_FINAL",
    "scientific_population":
        "all natural FP/Q flips; stable sentinels excluded",
    "conditions":25,
    "task_blocks":75,
    "K_values":KS,
    "method":"fold-local full uncapped endpoint",
    "pairing_gates":pairing_gates,
    "endpoint_rank": {
        "min":min(all_endpoint_ranks),
        "max":max(all_endpoint_ranks),
        "unique":sorted(set(all_endpoint_ranks)),
    },
    "endpoint_aggregate":endpoint_summary,
    "comparison_to_existing_r16_r2048":comparison,
    "files":{
        "block_level":str(block_csv),
        "endpoint_aggregate":str(endpoint_csv),
        "comparison":str(comparison_csv),
    }
}

final_json=OUT/"P2_COMPLETE_ENDPOINT_FINAL.json"
final_json.write_text(
    json.dumps(final,indent=2,sort_keys=True)+"\n"
)

print("="*100)
print("P2 COMPLETE ENDPOINT — PRIMARY MACRO TABLE")
print("="*100)

header=(
    f"{'K':>5} "
    f"{'r16F':>8} {'r2048F':>8} {'endF':>8} {'16/endF':>9} "
    f"{'r16R':>8} {'r2048R':>8} {'endR':>8} {'16/endR':>9} "
    f"{'r16BI':>8} {'r2048BI':>8} {'endBI':>8}"
)
print(header)

for r in comparison:
    print(
        f"{r['K']:>5} "
        f"{r['r16_macro_forward']:8.4f} "
        f"{r['r2048_macro_forward']:8.4f} "
        f"{r['endpoint_macro_forward']:8.4f} "
        f"{r['r16_over_endpoint_forward']:9.4f} "
        f"{r['r16_macro_reverse']:8.4f} "
        f"{r['r2048_macro_reverse']:8.4f} "
        f"{r['endpoint_macro_reverse']:8.4f} "
        f"{r['r16_over_endpoint_reverse']:9.4f} "
        f"{r['r16_macro_bidirectional']:8.4f} "
        f"{r['r2048_macro_bidirectional']:8.4f} "
        f"{r['endpoint_macro_bidirectional']:8.4f}"
    )

print()
print("="*100)
print("ENDPOINT MICRO CONDITIONAL COUPLING")
print("="*100)

for r in comparison:
    print(
        f"K={r['K']:>4} "
        f"F={r['endpoint_micro_forward']:.6f} "
        f"R={r['endpoint_micro_reverse']:.6f} "
        f"BI={r['endpoint_micro_bidirectional']:.6f} "
        f"R|F={r['endpoint_reverse_given_forward']:.6f} "
        f"F|R={r['endpoint_forward_given_reverse']:.6f}"
    )

print()
print("endpoint_rank_min =",min(all_endpoint_ranks))
print("endpoint_rank_max =",max(all_endpoint_ranks))
print(
    "endpoint_unique_ranks =",
    sorted(set(all_endpoint_ranks))
)

print()
print("pairing_gates =",json.dumps(pairing_gates,sort_keys=True))

print()
print("FILES:")
print(block_csv)
print(endpoint_csv)
print(comparison_csv)
print(final_json)

print()
print("P2_COMPLETE_ENDPOINT_AGGREGATION_PASS=true")
