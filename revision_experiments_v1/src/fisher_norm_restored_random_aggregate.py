#!/usr/bin/env python3
from pathlib import Path
import csv
import json
import hashlib
import statistics
import torch

ROOT=Path("/path/to/root")
WS=ROOT/"workspace"
NEW=WS/"revision_experiments_v1"
MECH=WS/"open_vocab_v1/mechanism_v1"
MOD=NEW/"10_fisher_norm_restored_random"
REG=NEW/"03_fisher_random/FISHER_RANDOM_CAUSAL_FORMAL_REGISTRY.tsv"
OUT=MOD/"summary"
OUT.mkdir(parents=True,exist_ok=True)

TASKS=["lambada","triviaqa","gsm8k"]

METHODS=[
    {
        "label":"core16",
        "source":"formal_A",
        "name":"quant_core_r16",
    },
    {
        "label":"fisher_removed",
        "source":"formal_A",
        "name":"quant_core_r16_minus_fisher95",
    },
    {
        "label":"fisher_removed_normmatch_core16",
        "source":"formal_A",
        "name":"quant_core_r16_minus_fisher95_normmatch",
    },
    {
        "label":"random_rankmatched",
        "source":"random",
        "name":"quant_core_r16_minus_random_rankmatched",
    },
    {
        "label":"random_remaining_normmatch_core16",
        "source":"fnrr",
        "name":"random_remaining_normmatch_core16",
    },
    {
        "label":"random_removed_normmatch_fisher_removed",
        "source":"fnrr",
        "name":"random_removed_normmatch_fisher_removed",
    },
]

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def mean(xs):
    return sum(xs)/len(xs)

def safe_div(a,b):
    return None if b==0 else a/b

def load(p):
    if not p.is_file():
        raise RuntimeError(f"missing payload {p}")
    return torch.load(
        p,
        map_location="cpu",
        weights_only=False,
    )

with REG.open(newline="") as f:
    registry=[
        r for r in csv.DictReader(f,delimiter="\t")
        if r["control"]=="random"
    ]

if len(registry)!=25:
    raise RuntimeError(
        f"expected 25 registry conditions, got {len(registry)}"
    )

blocks=[]
scale_primary=[]
scale_secondary=[]

pairing_gates={
    "same_row_ids":True,
    "same_analysis_folds":True,
    "same_fp_pred":True,
    "same_q_pred":True,
    "same_flip_row_indices":True,
    "same_natural_flip_count":True,
    "ordinary_random_points_to_same_formal_A":True,
    "fnrr_points_to_same_formal_A":True,
    "random_rank_matches_fisher_rank":True,
    "primary_normmatch_exact":True,
    "secondary_removed_normmatch_exact":True,
}

for row in sorted(
    registry,
    key=lambda r:int(r["array_id"])
):
    aid=int(row["array_id"])
    qz=row["quantizer"]
    cid=row["condition_id"]
    model=row["model_tag"]
    layer=int(row["layer"])

    for task in TASKS:
        pa=(
            MECH/"A/full"/qz/cid/
            f"layer_{layer}"/task/"causal.pt"
        )

        pr=(
            NEW/"03_fisher_random/causal/full"/
            qz/cid/f"layer_{layer}"/task/"causal.pt"
        )

        pn=(
            MOD/"causal/full"/
            qz/cid/f"layer_{layer}"/task/"causal.pt"
        )

        A=load(pa)
        R=load(pr)
        N=load(pn)

        # ----------------------------------------------------------
        # Strict row/population pairing
        # ----------------------------------------------------------
        if not (
            A["all_row_ids"]==
            R["all_row_ids"]==
            N["all_row_ids"]
        ):
            pairing_gates["same_row_ids"]=False
            raise RuntimeError(
                f"row-id mismatch aid={aid} task={task}"
            )

        if not (
            A["analysis_folds"]==
            R["analysis_folds"]==
            N["analysis_folds"]
        ):
            pairing_gates["same_analysis_folds"]=False
            raise RuntimeError(
                f"fold mismatch aid={aid} task={task}"
            )

        if not (
            torch.equal(A["fp_pred"],R["fp_pred"])
            and torch.equal(A["fp_pred"],N["fp_pred"])
        ):
            pairing_gates["same_fp_pred"]=False
            raise RuntimeError(
                f"FP baseline mismatch aid={aid} task={task}"
            )

        if not (
            torch.equal(A["q_pred"],R["q_pred"])
            and torch.equal(A["q_pred"],N["q_pred"])
        ):
            pairing_gates["same_q_pred"]=False
            raise RuntimeError(
                f"Q baseline mismatch aid={aid} task={task}"
            )

        if not (
            torch.equal(
                A["flip_row_indices"],
                R["flip_row_indices"],
            )
            and torch.equal(
                A["flip_row_indices"],
                N["flip_row_indices"],
            )
        ):
            pairing_gates["same_flip_row_indices"]=False
            raise RuntimeError(
                f"flip indices mismatch aid={aid} task={task}"
            )

        n=int(A["all_natural_flip_count"])

        if not (
            n==int(R["all_natural_flip_count"])
            ==int(N["all_natural_flip_count"])
        ):
            pairing_gates["same_natural_flip_count"]=False
            raise RuntimeError(
                f"flip count mismatch aid={aid} task={task}"
            )

        if int(A["flip_row_indices"].numel())!=n:
            raise RuntimeError(
                f"Formal-A flip tensor/count drift aid={aid}"
            )

        # Ensure both revision controls explicitly point at this exact
        # Formal-A task payload.
        ash=sha256_file(pa)

        if R.get("formal_A_baseline_sha256")!=ash:
            pairing_gates[
                "ordinary_random_points_to_same_formal_A"
            ]=False
            raise RuntimeError(
                f"ordinary random Formal-A provenance mismatch "
                f"aid={aid} task={task}"
            )

        if N.get("formal_A_baseline_sha256")!=ash:
            pairing_gates[
                "fnrr_points_to_same_formal_A"
            ]=False
            raise RuntimeError(
                f"FNRR Formal-A provenance mismatch "
                f"aid={aid} task={task}"
            )

        source_payload={
            "formal_A":A,
            "random":R,
            "fnrr":N,
        }

        method_index={}

        for source,x in source_payload.items():
            names=x["method_names"]
            if len(names)!=len(set(names)):
                raise RuntimeError(
                    f"duplicate method names source={source} "
                    f"aid={aid} task={task}"
                )
            method_index[source]={
                name:i for i,name in enumerate(names)
            }

        # ----------------------------------------------------------
        # Extra FNRR rowwise provenance gates
        # ----------------------------------------------------------
        if len(N["patch_meta"])!=n:
            raise RuntimeError(
                f"FNRR patch_meta count mismatch aid={aid}"
            )

        for j,z in enumerate(N["patch_meta"]):
            if (
                int(z["target_random_rank"])
                != int(z["fisher95_rank"])
            ):
                pairing_gates[
                    "random_rank_matches_fisher_rank"
                ]=False
                raise RuntimeError(
                    f"rank mismatch aid={aid} task={task} row={j}"
                )

            a=float(z["primary_patch_norm"])
            b=float(z["primary_target_core16_norm"])

            if abs(a-b)>1e-5*max(1.0,abs(a),abs(b)):
                pairing_gates["primary_normmatch_exact"]=False
                raise RuntimeError(
                    f"primary normmatch drift "
                    f"aid={aid} task={task} row={j}"
                )

            a2=float(z["secondary_removed_matched_norm"])
            b2=float(z["secondary_target_fisher_removed_norm"])

            if abs(a2-b2)>1e-5*max(1.0,abs(a2),abs(b2)):
                pairing_gates[
                    "secondary_removed_normmatch_exact"
                ]=False
                raise RuntimeError(
                    f"secondary normmatch drift "
                    f"aid={aid} task={task} row={j}"
                )

            scale_primary.append(
                float(z["primary_scale"])
            )
            scale_secondary.append(
                float(z["secondary_removed_scale"])
            )

        flips=A["flip_row_indices"].long()

        fp_target=A["fp_pred"][flips].long()
        q_target=A["q_pred"][flips].long()

        # Natural flips must really be flips.
        if torch.any(fp_target==q_target):
            raise RuntimeError(
                f"non-flip entered causal population "
                f"aid={aid} task={task}"
            )

        for spec in METHODS:
            source=spec["source"]
            name=spec["name"]
            label=spec["label"]

            x=source_payload[source]

            if name not in method_index[source]:
                raise RuntimeError(
                    f"missing method {name} "
                    f"source={source} aid={aid} task={task}"
                )

            j=method_index[source][name]

            qp=x["q_patched_pred"][:,j].long()
            fp=x["fp_patched_pred"][:,j].long()

            if len(qp)!=n or len(fp)!=n:
                raise RuntimeError(
                    f"prediction length mismatch "
                    f"{label} aid={aid} task={task}"
                )

            # Q receiver + (FP-Q) style patch:
            # success = moved to FP behavior.
            f_hit=(qp==fp_target)

            # FP receiver with opposite patch:
            # success = moved to Q behavior.
            r_hit=(fp==q_target)

            bi_hit=(f_hit & r_hit)

            fc=int(f_hit.sum())
            rc=int(r_hit.sum())
            bc=int(bi_hit.sum())

            blocks.append({
                "array_id":aid,
                "quantizer":qz,
                "condition_id":cid,
                "model_tag":model,
                "layer":layer,
                "task":task,
                "method":label,
                "method_source":source,
                "method_name":name,
                "natural_flip_rows":n,
                "forward_hits":fc,
                "reverse_hits":rc,
                "bidirectional_hits":bc,
                "forward_rate":fc/n,
                "reverse_rate":rc/n,
                "bidirectional_rate":bc/n,
            })

expected=25*3*len(METHODS)

if len(blocks)!=expected:
    raise RuntimeError(
        f"expected {expected} block-method rows, got {len(blocks)}"
    )

# ------------------------------------------------------------------
# Block-level CSV
# ------------------------------------------------------------------
block_csv=OUT/"FISHER_NORM_RESTORED_PAIRED_BLOCK_LEVEL.csv"

with block_csv.open("w",newline="") as f:
    w=csv.DictWriter(
        f,
        fieldnames=list(blocks[0].keys()),
    )
    w.writeheader()
    w.writerows(blocks)

# ------------------------------------------------------------------
# Aggregate helpers
# ------------------------------------------------------------------
def aggregate(ss):
    rows=sum(r["natural_flip_rows"] for r in ss)
    fh=sum(r["forward_hits"] for r in ss)
    rh=sum(r["reverse_hits"] for r in ss)
    bh=sum(r["bidirectional_hits"] for r in ss)

    return {
        "blocks":len(ss),
        "rows":rows,

        "micro_forward_rate":fh/rows,
        "micro_reverse_rate":rh/rows,
        "micro_bidirectional_rate":bh/rows,
        "micro_reverse_given_forward":
            safe_div(bh,fh),
        "micro_forward_given_reverse":
            safe_div(bh,rh),

        "macro_forward_rate":
            mean([r["forward_rate"] for r in ss]),
        "macro_reverse_rate":
            mean([r["reverse_rate"] for r in ss]),
        "macro_bidirectional_rate":
            mean([r["bidirectional_rate"] for r in ss]),
    }

summary=[]

for spec in METHODS:
    label=spec["label"]
    ss=[r for r in blocks if r["method"]==label]

    if len(ss)!=75:
        raise RuntimeError(
            f"{label}: expected 75 blocks, got {len(ss)}"
        )

    summary.append({
        "method":label,
        **aggregate(ss),
    })

# ------------------------------------------------------------------
# By quantizer
# ------------------------------------------------------------------
byq=[]

for spec in METHODS:
    label=spec["label"]

    for qz in ["gptq","awq","rtn"]:
        ss=[
            r for r in blocks
            if r["method"]==label
            and r["quantizer"]==qz
        ]

        expected_q={
            "gptq":30,
            "awq":30,
            "rtn":15,
        }[qz]

        if len(ss)!=expected_q:
            raise RuntimeError(
                f"{label}/{qz}: expected "
                f"{expected_q} blocks, got {len(ss)}"
            )

        byq.append({
            "method":label,
            "quantizer":qz,
            **aggregate(ss),
        })

summary_csv=OUT/"FISHER_NORM_RESTORED_METHOD_SUMMARY.csv"

with summary_csv.open("w",newline="") as f:
    w=csv.DictWriter(
        f,
        fieldnames=list(summary[0].keys()),
    )
    w.writeheader()
    w.writerows(summary)

byq_csv=OUT/"FISHER_NORM_RESTORED_BY_QUANTIZER.csv"

with byq_csv.open("w",newline="") as f:
    w=csv.DictWriter(
        f,
        fieldnames=list(byq[0].keys()),
    )
    w.writeheader()
    w.writerows(byq)

S={r["method"]:r for r in summary}

# ------------------------------------------------------------------
# Reviewer-targeted contrasts
# ------------------------------------------------------------------
def gap_pp(a,b,field):
    return 100.0*(S[a][field]-S[b][field])

contrasts={
    "primary_geometry_test":{
        "fisher_method":
            "fisher_removed_normmatch_core16",
        "random_method":
            "random_remaining_normmatch_core16",

        "macro_forward_gap_fisher_minus_random_pp":
            gap_pp(
                "fisher_removed_normmatch_core16",
                "random_remaining_normmatch_core16",
                "macro_forward_rate",
            ),

        "macro_reverse_gap_fisher_minus_random_pp":
            gap_pp(
                "fisher_removed_normmatch_core16",
                "random_remaining_normmatch_core16",
                "macro_reverse_rate",
            ),

        "macro_bidirectional_gap_fisher_minus_random_pp":
            gap_pp(
                "fisher_removed_normmatch_core16",
                "random_remaining_normmatch_core16",
                "macro_bidirectional_rate",
            ),

        "micro_forward_gap_fisher_minus_random_pp":
            gap_pp(
                "fisher_removed_normmatch_core16",
                "random_remaining_normmatch_core16",
                "micro_forward_rate",
            ),

        "micro_reverse_gap_fisher_minus_random_pp":
            gap_pp(
                "fisher_removed_normmatch_core16",
                "random_remaining_normmatch_core16",
                "micro_reverse_rate",
            ),
    },

    "magnitude_effect_on_random":{
        "ordinary_random":
            "random_rankmatched",
        "normmatched_random":
            "random_remaining_normmatch_core16",

        "macro_forward_change_pp":
            gap_pp(
                "random_remaining_normmatch_core16",
                "random_rankmatched",
                "macro_forward_rate",
            ),

        "macro_reverse_change_pp":
            gap_pp(
                "random_remaining_normmatch_core16",
                "random_rankmatched",
                "macro_reverse_rate",
            ),

        "macro_bidirectional_change_pp":
            gap_pp(
                "random_remaining_normmatch_core16",
                "random_rankmatched",
                "macro_bidirectional_rate",
            ),
    },

    "magnitude_effect_on_fisher_remaining":{
        "ordinary_fisher_remaining":
            "fisher_removed",
        "normmatched_fisher_remaining":
            "fisher_removed_normmatch_core16",

        "macro_forward_change_pp":
            gap_pp(
                "fisher_removed_normmatch_core16",
                "fisher_removed",
                "macro_forward_rate",
            ),

        "macro_reverse_change_pp":
            gap_pp(
                "fisher_removed_normmatch_core16",
                "fisher_removed",
                "macro_reverse_rate",
            ),

        "macro_bidirectional_change_pp":
            gap_pp(
                "fisher_removed_normmatch_core16",
                "fisher_removed",
                "macro_bidirectional_rate",
            ),
    },

    "secondary_removed_component_match":{
        "method":
            "random_removed_normmatch_fisher_removed",

        "macro_forward_rate":
            S[
                "random_removed_normmatch_fisher_removed"
            ]["macro_forward_rate"],

        "macro_reverse_rate":
            S[
                "random_removed_normmatch_fisher_removed"
            ]["macro_reverse_rate"],

        "macro_bidirectional_rate":
            S[
                "random_removed_normmatch_fisher_removed"
            ]["macro_bidirectional_rate"],
    },
}

scale_diag={
    "primary_scale":{
        "count":len(scale_primary),
        "mean":mean(scale_primary),
        "median":statistics.median(scale_primary),
        "min":min(scale_primary),
        "max":max(scale_primary),
    },
    "secondary_removed_scale":{
        "count":len(scale_secondary),
        "mean":mean(scale_secondary),
        "median":statistics.median(scale_secondary),
        "min":min(scale_secondary),
        "max":max(scale_secondary),
    },
}

final={
    "status":"PASS",
    "artifact":
        "FISHER_NORM_RESTORED_RANDOM_PAIRED_FINAL",
    "conditions":25,
    "task_blocks":75,
    "natural_flip_rows":
        S["core16"]["rows"],
    "methods":[x["label"] for x in METHODS],
    "pairing_gates":pairing_gates,
    "aggregate":summary,
    "by_quantizer":byq,
    "contrasts":contrasts,
    "normmatch_scale_diagnostics":scale_diag,
    "files":{
        "block_level":str(block_csv),
        "method_summary":str(summary_csv),
        "by_quantizer":str(byq_csv),
    },
}

final_json=OUT/"FISHER_NORM_RESTORED_RANDOM_FINAL.json"

final_json.write_text(
    json.dumps(
        final,
        indent=2,
        sort_keys=True,
    )+"\n"
)

print("="*112)
print("FISHER SPECIFICITY — PAIRED FINAL TABLE")
print("="*112)

print(
    f"{'method':42s} "
    f"{'macroF':>9} "
    f"{'macroR':>9} "
    f"{'macroBI':>9} "
    f"{'microF':>9} "
    f"{'microR':>9} "
    f"{'microBI':>9} "
    f"{'R|F':>9} "
    f"{'F|R':>9}"
)

for r in summary:
    print(
        f"{r['method']:42s} "
        f"{r['macro_forward_rate']:9.5f} "
        f"{r['macro_reverse_rate']:9.5f} "
        f"{r['macro_bidirectional_rate']:9.5f} "
        f"{r['micro_forward_rate']:9.5f} "
        f"{r['micro_reverse_rate']:9.5f} "
        f"{r['micro_bidirectional_rate']:9.5f} "
        f"{r['micro_reverse_given_forward']:9.5f} "
        f"{r['micro_forward_given_reverse']:9.5f}"
    )

print()
print("="*112)
print("PRIMARY GEOMETRY TEST")
print("="*112)
print(json.dumps(
    contrasts["primary_geometry_test"],
    indent=2,
))

print()
print("="*112)
print("RANDOM MAGNITUDE EFFECT")
print("="*112)
print(json.dumps(
    contrasts["magnitude_effect_on_random"],
    indent=2,
))

print()
print("="*112)
print("FISHER-REMAINING MAGNITUDE EFFECT")
print("="*112)
print(json.dumps(
    contrasts["magnitude_effect_on_fisher_remaining"],
    indent=2,
))

print()
print("="*112)
print("NORM-MATCH SCALE DIAGNOSTICS")
print("="*112)
print(json.dumps(
    scale_diag,
    indent=2,
))

print()
print("pairing_gates =")
print(json.dumps(
    pairing_gates,
    indent=2,
    sort_keys=True,
))

print()
print("FILES:")
print(block_csv)
print(summary_csv)
print(byq_csv)
print(final_json)

print()
print(
    "FISHER_NORM_RESTORED_AGGREGATION_PASS=true"
)
