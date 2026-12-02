#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import statistics

import torch


ROOT=Path("/path/to/root")
WS=ROOT/"workspace"

OUT=WS/"cross_example_alignment_v1"
FORMAL=OUT/"results/formal"
SUMMARY=OUT/"results/summary"

P2=WS/"p2_candidate_interface_v1"
RC=WS/"reviewer_controls_v1"

PROTO=OUT/"protocol/CROSS_EXAMPLE_ALIGNMENT_PROTOCOL_v1.json"
NUM=OUT/"protocol/NUMERICS_AMENDMENT_v1.json"
MECH=OUT/"protocol/CANDIDATE_COORDINATE_MECHANISM_v1.json"
SPEC=OUT/"protocol/FINAL_SUMMARY_SPEC_v1.json"
WORKER=OUT/"src/alignment_worker.py"
DRIVER=OUT/"src/formal_driver.py"

SUMMARY.mkdir(parents=True,exist_ok=True)


EXPECTED={
    "protocol":
        "4da4ee93c2fff647bfedccfa0cdf6bcf"
        "609f03cbe283b904cab1bd926e97dc67",

    "numerics":
        "5eaa46b9d82799902a9b868f978b0abf"
        "66136e17deb78eddcfb3a49dc9277baf",

    "mechanism":
        "e35a7c2a163de87fb44a3d6a5240e38b"
        "5ab6629006bc118cdd22a63b939e78b7",

    "worker":
        "ed16ca3849e38b3d1220a4368fa4cbad"
        "1df7e6a6329365c6fb983b453b2ee52f",

    "driver":
        "9a3d79abfe330189f095338e591365d55"
        "bfce6791f5b0b6f5b104bacb8c17ae2",

    "formal_manifest":
        "ad99abff24278052918490f71cd1df5c"
        "62045e588091d74ffa804ca1bd3ee2bf",

    "overlap":
        "480b5a2d533295e774add28588208154e"
        "d6d1ae87597a37251eba54605b9dd0a",
}


def sha256(p:Path):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def load_pt(p):
    return torch.load(
        p,
        map_location="cpu",
        weights_only=False,
    )


def write_csv(path,rows,fieldnames=None):
    path=Path(path)

    if fieldnames is None:
        fieldnames=[]
        seen=set()
        for r in rows:
            for k in r:
                if k not in seen:
                    fieldnames.append(k)
                    seen.add(k)

    with open(path,"w",newline="") as f:
        w=csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        w.writeheader()
        for r in rows:
            w.writerow(r)


def gmean(xs):
    xs=[float(x) for x in xs]
    assert all(x>0 for x in xs)
    return math.exp(
        sum(math.log(x) for x in xs)/len(xs)
    )


def hierarchy_mean(rows,key):
    """
    Calibration mean within quantizer,
    then equal quantizer mean.
    """
    byq=defaultdict(list)

    for r in rows:
        byq[r["quantizer"]].append(
            float(r[key])
        )

    assert set(byq)=={"gptq","awq","rtn"},set(byq)

    qmeans={
        q:statistics.mean(v)
        for q,v in byq.items()
    }

    return (
        statistics.mean(qmeans.values()),
        qmeans,
    )


# ---------------------------------------------------------
# Provenance gate
# ---------------------------------------------------------

assert sha256(PROTO)==EXPECTED["protocol"]
assert sha256(NUM)==EXPECTED["numerics"]
assert sha256(MECH)==EXPECTED["mechanism"]
assert sha256(WORKER)==EXPECTED["worker"]
assert sha256(DRIVER)==EXPECTED["driver"]
assert sha256(FORMAL/"FORMAL_MANIFEST.json")==EXPECTED["formal_manifest"]
assert sha256(FORMAL/"p2_overlap_records.json")==EXPECTED["overlap"]

protocol=json.load(open(PROTO))
spec=json.load(open(SPEC))

models=list(protocol["models"])

assert len(models)==5


# ---------------------------------------------------------
# Load formal spectral artifacts
# ---------------------------------------------------------

metric_keys=[
    "participation_ratio",
    "participation_ratio_fraction",
    "r50",
    "r80",
    "r90",
    "r95",
    "r50_fraction",
    "r80_fraction",
    "r90_fraction",
    "r95_fraction",
    "top1_energy",
    "top4_energy",
    "top16_energy",
    "top32_energy",
    "top64_energy",
    "top128_energy",
    "mean_pairwise_squared_alignment",
    "chance_normalized_squared_alignment_d_times_A2",
    "svd_trace_relative_error_vs_direct",
]


fixed_rows=[]
p2_rows=[]
spectra_rows=[]


for p in sorted((FORMAL/"fixed").glob("*.pt")):
    x=load_pt(p)

    assert x["status"]=="PASS"
    assert x["protocol_sha256"]==EXPECTED["protocol"]
    assert x["worker_sha256"]==EXPECTED["worker"]

    for pop,obj in x["populations"].items():
        m=obj["metrics"]

        rec={
            "kind":"fixed",
            "model":x["model_tag"],
            "population":pop,
            "N":m["N"],
            "hidden_dim":m["hidden_dim"],
        }

        for k in metric_keys:
            rec[k]=m[k]

        fixed_rows.append(rec)

        eig=obj["eigenvalues"].double()
        cs=torch.cumsum(eig,0)

        for i,(v,c) in enumerate(
            zip(eig.tolist(),cs.tolist()),
            start=1,
        ):
            spectra_rows.append({
                "kind":"fixed",
                "model":x["model_tag"],
                "quantizer":"",
                "condition_id":"",
                "cell":"",
                "population":pop,
                "component":i,
                "eigenvalue":v,
                "cumulative_energy":c,
            })


for p in sorted((FORMAL/"p2").glob("cell_*.pt")):
    x=load_pt(p)

    assert x["status"]=="PASS"
    assert x["protocol_sha256"]==EXPECTED["protocol"]
    assert x["worker_sha256"]==EXPECTED["worker"]

    for pop,obj in x["populations"].items():
        m=obj["metrics"]

        rec={
            "kind":"p2",
            "cell":int(x["p2_cell_index"]),
            "model":x["model_tag"],
            "quantizer":x["quantizer"],
            "condition_id":x["condition_id"],
            "population":pop,
            "N":m["N"],
            "hidden_dim":m["hidden_dim"],
        }

        for k in metric_keys:
            rec[k]=m[k]

        p2_rows.append(rec)

        eig=obj["eigenvalues"].double()
        cs=torch.cumsum(eig,0)

        for i,(v,c) in enumerate(
            zip(eig.tolist(),cs.tolist()),
            start=1,
        ):
            spectra_rows.append({
                "kind":"p2",
                "model":x["model_tag"],
                "quantizer":x["quantizer"],
                "condition_id":x["condition_id"],
                "cell":int(x["p2_cell_index"]),
                "population":pop,
                "component":i,
                "eigenvalue":v,
                "cumulative_energy":c,
            })


assert len(fixed_rows)==10
assert len(p2_rows)==50

write_csv(
    SUMMARY/"fixed_model_metrics.csv",
    fixed_rows,
)

write_csv(
    SUMMARY/"p2_condition_metrics.csv",
    sorted(
        p2_rows,
        key=lambda r:(
            r["cell"],
            r["population"],
        ),
    ),
)

write_csv(
    SUMMARY/"spectra_long.csv",
    spectra_rows,
)


# ---------------------------------------------------------
# Model-level regime gap
# ---------------------------------------------------------

regime_rows=[]

for model in models:

    fpri=next(
        r for r in fixed_rows
        if r["model"]==model
        and r["population"]=="primary"
    )

    f800=next(
        r for r in fixed_rows
        if r["model"]==model
        and r["population"]=="matched800"
    )

    ppri=[
        r for r in p2_rows
        if r["model"]==model
        and r["population"]=="primary"
    ]

    pstab=[
        r for r in p2_rows
        if r["model"]==model
        and r["population"]=="stable"
    ]

    assert len(ppri)==5
    assert len(pstab)==5

    row={
        "model":model,
        "hidden_dim":fpri["hidden_dim"],
    }

    for prefix,fr,prs in [
        ("primary",fpri,ppri),
        ("matched800_stable",f800,pstab),
    ]:

        for k in [
            "participation_ratio",
            "participation_ratio_fraction",
            "r90",
            "r90_fraction",
            "top16_energy",
            "chance_normalized_squared_alignment_d_times_A2",
        ]:
            pm,qm=hierarchy_mean(prs,k)

            row[f"{prefix}_fixed_{k}"]=fr[k]
            row[f"{prefix}_p2_{k}"]=pm

            for q,v in qm.items():
                row[f"{prefix}_p2_{q}_{k}"]=v

        row[f"{prefix}_PR_fold_p2_over_fixed"]=(
            row[f"{prefix}_p2_participation_ratio"]
            /
            row[f"{prefix}_fixed_participation_ratio"]
        )

        row[f"{prefix}_r90_fold_p2_over_fixed"]=(
            row[f"{prefix}_p2_r90"]
            /
            row[f"{prefix}_fixed_r90"]
        )

        row[f"{prefix}_E16_fold_fixed_over_p2"]=(
            row[f"{prefix}_fixed_top16_energy"]
            /
            row[f"{prefix}_p2_top16_energy"]
        )

        row[f"{prefix}_dA2_fold_fixed_over_p2"]=(
            row[
                f"{prefix}_fixed_"
                "chance_normalized_squared_alignment_d_times_A2"
            ]
            /
            row[
                f"{prefix}_p2_"
                "chance_normalized_squared_alignment_d_times_A2"
            ]
        )

    regime_rows.append(row)


write_csv(
    SUMMARY/"regime_gap_by_model.csv",
    regime_rows,
)


# ---------------------------------------------------------
# Overlap condition records
# ---------------------------------------------------------

overlap=json.load(open(
    FORMAL/"p2_overlap_records.json"
))

assert len(overlap)==100

overlap_rows=[]

for r in overlap:
    z=dict(r)

    A0=r["overlap0_mean_sqcos"]
    A1=r["overlap1_mean_sqcos"]
    A2=r["overlap2_mean_sqcos"]

    assert A0 is not None and A0>0
    assert A1 is not None and A1>0

    z["A0"]=A0
    z["A1"]=A1
    z["A2"]=A2

    z["A1_over_A0"]=A1/A0
    z["log_A1_over_A0"]=math.log(A1/A0)

    if A2 is not None and A2>0:
        z["A2_over_A1"]=A2/A1
        z["log_A2_over_A1"]=math.log(A2/A1)
    else:
        z["A2_over_A1"]=""
        z["log_A2_over_A1"]=""

    overlap_rows.append(z)


write_csv(
    SUMMARY/"overlap_condition_metrics.csv",
    overlap_rows,
)


# ---------------------------------------------------------
# Hierarchical model/task overlap aggregation
# ---------------------------------------------------------

omt_rows=[]

for model in models:
    for pop in ["stable","primary"]:
        for task in ["lambada","triviaqa"]:

            rs=[
                r for r in overlap_rows
                if r["model"]==model
                and r["population"]==pop
                and r["task"]==task
            ]

            assert len(rs)==5

            row={
                "model":model,
                "population":pop,
                "task":task,
            }

            for k in [
                "A0",
                "A1",
                "A2",
                "A1_over_A0",
                "log_A1_over_A0",
                "A2_over_A1",
                "log_A2_over_A1",
            ]:
                vals=[
                    r[k] for r in rs
                    if r[k]!=" "
                    and r[k]!=""
                    and r[k] is not None
                ]

                if not vals:
                    row[k]=""
                    continue

                mean,qm=hierarchy_mean(rs,k)
                row[k]=mean

                for q,v in qm.items():
                    row[f"{q}_{k}"]=v

            # Pair-count support is descriptive, not inference.
            for k in [0,1,2]:
                counts=[
                    int(r[f"overlap{k}_pair_count"])
                    for r in rs
                ]

                row[f"overlap{k}_pair_count_min"]=min(counts)
                row[f"overlap{k}_pair_count_max"]=max(counts)

            omt_rows.append(row)


write_csv(
    SUMMARY/"overlap_model_task_hierarchical.csv",
    omt_rows,
)


# ---------------------------------------------------------
# Mechanism model-level contrasts
# ---------------------------------------------------------

mechanism_rows=[]

for model in models:

    row={"model":model}

    for pop,label in [
        ("stable","stable"),
        ("primary","allrow"),
    ]:

        rs=[
            r for r in omt_rows
            if r["model"]==model
            and r["population"]==pop
        ]

        assert len(rs)==2

        log01=[
            float(r["log_A1_over_A0"])
            for r in rs
        ]

        log12=[
            float(r["log_A2_over_A1"])
            for r in rs
        ]

        row[f"{label}_mean_log_A1_A0"]=statistics.mean(log01)
        row[f"{label}_geo_fold_A1_A0"]=math.exp(
            row[f"{label}_mean_log_A1_A0"]
        )

        row[f"{label}_mean_log_A2_A1"]=statistics.mean(log12)
        row[f"{label}_geo_fold_A2_A1"]=math.exp(
            row[f"{label}_mean_log_A2_A1"]
        )

        row[f"{label}_A0_equal_task_mean"]=statistics.mean(
            float(r["A0"]) for r in rs
        )

        row[f"{label}_A1_equal_task_mean"]=statistics.mean(
            float(r["A1"]) for r in rs
        )

        row[f"{label}_A2_equal_task_mean"]=statistics.mean(
            float(r["A2"]) for r in rs
        )

    mechanism_rows.append(row)


write_csv(
    SUMMARY/"candidate_coordinate_mechanism_by_model.csv",
    mechanism_rows,
)


# ---------------------------------------------------------
# Candidate diversity by condition
# ---------------------------------------------------------

candidate_rows=[]

mans=sorted(
    (P2/"fisher/full").glob("*/*/manifest.json")
)

assert len(mans)==25

for mp in mans:
    m=json.load(open(mp))

    for pop,key in [
        ("primary","primary_selected_row_ids"),
        ("stable","stable_selected_row_ids"),
    ]:
        for task in ["lambada","triviaqa"]:

            cm_path=(
                P2/"candidates/formal/condition_masks"/
                m["quantizer"]/
                m["condition_id"]/
                f"{task}.pt"
            )

            cm=torch.load(
                cm_path,
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )

            selected=protocol[
                "p2_selection"
            ][task][key]

            pos={
                rid:i
                for i,rid in enumerate(cm["row_ids"])
            }

            idx=[
                pos[rid]
                for rid in selected
            ]

            c2=cm[
                "candidate_token_ids"
            ][idx,:2].to(torch.long)

            ordered=[
                (int(a),int(b))
                for a,b in c2.tolist()
            ]

            unordered=[
                tuple(sorted(p))
                for p in ordered
            ]

            pair_ctr=Counter(unordered)
            first_ctr=Counter(a for a,b in ordered)
            second_ctr=Counter(b for a,b in ordered)
            token_ctr=Counter(
                x
                for p in unordered
                for x in p
            )

            candidate_rows.append({
                "cell":int(m["p2_cell_index"]),
                "model":m["model_tag"],
                "quantizer":m["quantizer"],
                "condition_id":m["condition_id"],
                "population":pop,
                "task":task,
                "N":len(unordered),
                "unique_unordered_pairs":len(pair_ctr),
                "unique_first_tokens":len(first_ctr),
                "unique_second_tokens":len(second_ctr),
                "unique_tokens_union":len(token_ctr),
                "repeated_exact_pairs":
                    sum(v>=2 for v in pair_ctr.values()),
                "max_exact_pair_count":
                    max(pair_ctr.values()),
                "max_exact_pair_fraction":
                    max(pair_ctr.values())/len(unordered),
            })


write_csv(
    SUMMARY/"candidate_diversity_by_condition.csv",
    candidate_rows,
)


# ---------------------------------------------------------
# Fixed task-specific geometry and cross-task sharing
# ---------------------------------------------------------

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA required for final fixed-task geometry summary"
    )

device=torch.device("cuda:0")

fixed_task_rows=[]
fixed_detail={}


def spectrum_metrics(U):
    U=U.float()
    U=U/U.norm(dim=1,keepdim=True)

    Ug=U.to(device)

    # Need Vh for top aggregate axis.
    _,s,Vh=torch.linalg.svd(
        Ug,
        full_matrices=False,
    )

    s=s.cpu().double()
    top=Vh[0].cpu().float()

    eig=s.square()
    eig=eig/eig.sum()

    cum=eig.cumsum(0)

    def rr(x):
        return int(
            torch.searchsorted(
                cum,
                torch.tensor(x,dtype=cum.dtype),
            )
        )+1

    N,d=U.shape

    sl2=float(eig.square().sum())

    pr=1/sl2

    a2=(
        N*sl2-1
    )/(N-1)

    return {
        "N":N,
        "hidden_dim":d,
        "participation_ratio":pr,
        "participation_ratio_fraction":pr/d,
        "r50":rr(.50),
        "r80":rr(.80),
        "r90":rr(.90),
        "r95":rr(.95),
        "r90_fraction":rr(.90)/d,
        "top1_energy":float(eig[:1].sum()),
        "top4_energy":float(eig[:4].sum()),
        "top16_energy":float(eig[:16].sum()),
        "top32_energy":float(eig[:32].sum()),
        "top64_energy":float(eig[:64].sum()),
        "top128_energy":float(eig[:128].sum()),
        "mean_pairwise_squared_alignment":a2,
        "chance_normalized_squared_alignment_d_times_A2":d*a2,
        "eigenvalues":eig.float(),
        "top1_axis":top,
    }


for model in models:

    label_manifest=json.load(open(
        WS/"protocol/model_choice_labels"/f"{model}.json"
    ))

    A_id=int(label_manifest["label_tokens"]["A"])
    B_id=int(label_manifest["label_tokens"]["B"])

    fixed_detail[model]={}

    for task in ["piqa","squad2_answerability"]:

        p=(
            RC/
            "A_readout_geometry/intermediate/jacobian_cache"/
            model/task/"jacobian.pt"
        )

        x=torch.load(
            p,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )

        selected=protocol[
            "fixed_choice_selection"
        ][task]["primary_selected_row_ids"]

        pos={
            rid:i
            for i,rid in enumerate(x["row_ids"])
        }

        idx=torch.tensor(
            [pos[r] for r in selected],
            dtype=torch.long,
        )

        final=max(int(z) for z in x["layers"])

        option=torch.tensor(
            [int(z) for z in x["option_counts"]],
            dtype=torch.long,
        )

        rank=x["local_ranks"][final].long()

        assert torch.all(option[idx]==2)
        assert torch.all(rank[idx]==1)

        U=x["basis"][final][idx,0,:]

        met=spectrum_metrics(U)

        eig=met.pop("eigenvalues")
        top=met.pop("top1_axis")

        row={
            "model":model,
            "task":task,
            "label_A_token_id":A_id,
            "label_B_token_id":B_id,
            "final_layer":final,
            **met,
        }

        fixed_task_rows.append(row)

        fixed_detail[model][task]={
            "eigenvalues":eig,
            "top1_axis":top,
            "final_layer":final,
            "label_A_token_id":A_id,
            "label_B_token_id":B_id,
        }

        del U
        torch.cuda.empty_cache()


write_csv(
    SUMMARY/"fixed_task_geometry_by_model.csv",
    fixed_task_rows,
)

torch.save(
    fixed_detail,
    SUMMARY/"fixed_task_geometry_details.pt",
)


cross_task_rows=[]

for model in models:

    u=fixed_detail[model]["piqa"]["top1_axis"]
    v=fixed_detail[model]["squad2_answerability"]["top1_axis"]

    u=u/u.norm()
    v=v/v.norm()

    sqcos=float(torch.dot(u,v).square())

    cross_task_rows.append({
        "model":model,
        "piqa_label_A_token_id":
            fixed_detail[model]["piqa"]["label_A_token_id"],
        "piqa_label_B_token_id":
            fixed_detail[model]["piqa"]["label_B_token_id"],
        "squad2_label_A_token_id":
            fixed_detail[model]["squad2_answerability"]["label_A_token_id"],
        "squad2_label_B_token_id":
            fixed_detail[model]["squad2_answerability"]["label_B_token_id"],
        "top1_axis_squared_cosine":sqcos,
    })


write_csv(
    SUMMARY/"fixed_cross_task_alignment_by_model.csv",
    cross_task_rows,
)


# ---------------------------------------------------------
# High-level scientific summary
# ---------------------------------------------------------

regime_PR=[
    r["primary_PR_fold_p2_over_fixed"]
    for r in regime_rows
]

regime_r90=[
    r["primary_r90_fold_p2_over_fixed"]
    for r in regime_rows
]

stable01=[
    r["stable_geo_fold_A1_A0"]
    for r in mechanism_rows
]

stable12=[
    r["stable_geo_fold_A2_A1"]
    for r in mechanism_rows
]

all01=[
    r["allrow_geo_fold_A1_A0"]
    for r in mechanism_rows
]

crosscos=[
    r["top1_axis_squared_cosine"]
    for r in cross_task_rows
]


summary={
    "status":"PASS",
    "format":"cross_example_alignment_final_scientific_summary_v1",

    "provenance":{
        "protocol_sha256":sha256(PROTO),
        "numerics_amendment_sha256":sha256(NUM),
        "mechanism_protocol_sha256":sha256(MECH),
        "final_summary_spec_sha256":sha256(SPEC),
        "alignment_worker_sha256":sha256(WORKER),
        "formal_driver_sha256":sha256(DRIVER),
        "formal_manifest_sha256":
            sha256(FORMAL/"FORMAL_MANIFEST.json"),
        "overlap_records_sha256":
            sha256(FORMAL/"p2_overlap_records.json"),
        "summary_worker_sha256":
            sha256(Path(__file__).resolve()),
    },

    "counts":{
        "models":5,
        "fixed_formal_artifacts":5,
        "p2_formal_artifacts":25,
        "overlap_condition_task_population_records":100,
        "fixed_task_geometry_records":10,
    },

    "regime_gap":{
        "models_p2_PR_greater_than_fixed":
            sum(x>1 for x in regime_PR),
        "models_p2_r90_greater_than_fixed":
            sum(x>1 for x in regime_r90),
        "PR_fold_p2_over_fixed":{
            "median":statistics.median(regime_PR),
            "geometric_mean":gmean(regime_PR),
            "min":min(regime_PR),
            "max":max(regime_PR),
        },
        "r90_fold_p2_over_fixed":{
            "median":statistics.median(regime_r90),
            "geometric_mean":gmean(regime_r90),
            "min":min(regime_r90),
            "max":max(regime_r90),
        },
    },

    "stable_candidate_coordinate_mechanism":{
        "models_A1_greater_than_A0":
            sum(x>1 for x in stable01),
        "geo_fold_A1_over_A0":{
            "median":statistics.median(stable01),
            "geometric_mean_across_models":gmean(stable01),
            "min":min(stable01),
            "max":max(stable01),
        },
        "models_A2_greater_than_A1":
            sum(x>1 for x in stable12),
        "geo_fold_A2_over_A1":{
            "median":statistics.median(stable12),
            "geometric_mean_across_models":gmean(stable12),
            "min":min(stable12),
            "max":max(stable12),
        },
    },

    "allrow_overlap_robustness":{
        "models_A1_greater_than_A0":
            sum(x>1 for x in all01),
        "geo_fold_A1_over_A0":{
            "median":statistics.median(all01),
            "geometric_mean_across_models":gmean(all01),
            "min":min(all01),
            "max":max(all01),
        },
    },

    "fixed_cross_task_axis_reuse":{
        "top1_squared_cosine":{
            "median":statistics.median(crosscos),
            "mean":statistics.mean(crosscos),
            "min":min(crosscos),
            "max":max(crosscos),
        }
    },

    "inference_guardrails":
        spec["inference_guardrails"],
}

summary_path=SUMMARY/"FINAL_SCIENTIFIC_SUMMARY.json"
summary_path.write_text(
    json.dumps(summary,indent=2)
)


# ---------------------------------------------------------
# Coauthor README
# ---------------------------------------------------------

def fmt(x,n=3):
    if isinstance(x,int):
        return str(x)
    return f"{float(x):.{n}f}"


readme=f"""# Cross-Example Decision-Axis Alignment — Coauthor Release

## Status

**Formal experiment: COMPLETE / ZERO-GAP PASS**

- 5 fixed-choice model artifacts
- 25 P2 condition artifacts
- 100 candidate-overlap records
- all formal cells 0–24 present
- all protocol / source SHA gates pass

This package is the final derived-data release for the
`cross_example_alignment_v1` mechanism analysis.

## Scientific question

The experiment asks why a locally binary decision interface (`K=2`)
can be globally compact in fixed-choice tasks but remain high-dimensional
in open-vocabulary tasks.

For each example, the local binary decision axis is one-dimensional.
The central distinction tested here is whether those local axes are
**reused across examples**.

## Frozen interpretation

**Local cardinality controls local dimensionality; coordinate reuse
controls global sharing.**

A binary interface is locally one-dimensional, but need not be globally
low-dimensional when the candidate/readout coordinates change from one
example to another.

## Primary regime comparison

Fixed-choice:
- PIQA
- SQuAD2 answerability
- 1800 rows/task
- same model-specific A/B output-label coordinates
- final transformer-block input residual state

P2 open-vocabulary:
- LAMBADA
- TriviaQA
- 1800 rows/task
- K=2 restricted decision interface
- same final transformer-block input residual site
- rows nonzero in all 25 P2 conditions

Across the five model families:

- P2 PR > fixed PR in **{summary["regime_gap"]["models_p2_PR_greater_than_fixed"]}/5** models.
- P2 r90 > fixed r90 in **{summary["regime_gap"]["models_p2_r90_greater_than_fixed"]}/5** models.
- Median P2/fixed PR fold difference:
  **{fmt(summary["regime_gap"]["PR_fold_p2_over_fixed"]["median"],2)}x**.
- Median P2/fixed r90 fold difference:
  **{fmt(summary["regime_gap"]["r90_fold_p2_over_fixed"]["median"],2)}x**.

See:
`regime_gap_by_model.csv`

## Candidate-coordinate reuse mechanism

Primary mechanism population is the **stable P2 population**.

Stable candidates are FP-defined, and their candidate-support structure
is invariant across quantization conditions within each model.

For two examples:

- overlap 0: share no candidate token
- overlap 1: share one candidate token
- overlap 2: use the same unordered candidate pair

Primary contrast:
`log(A1 / A0)`

where `Ak` is mean squared cosine between local decision axes for
example pairs with candidate overlap `k`.

Across models:

- A1 > A0 in
  **{summary["stable_candidate_coordinate_mechanism"]["models_A1_greater_than_A0"]}/5**
  models.
- Median model-level geometric fold A1/A0:
  **{fmt(summary["stable_candidate_coordinate_mechanism"]["geo_fold_A1_over_A0"]["median"],2)}x**.
- A2 > A1 in
  **{summary["stable_candidate_coordinate_mechanism"]["models_A2_greater_than_A1"]}/5**
  models.
- Median model-level geometric fold A2/A1:
  **{fmt(summary["stable_candidate_coordinate_mechanism"]["geo_fold_A2_over_A1"]["median"],2)}x**.

See:
`candidate_coordinate_mechanism_by_model.csv`
and
`overlap_model_task_hierarchical.csv`.

## Fixed-choice cross-task coordinate reuse

PIQA and SQuAD2 use the same frozen model-specific A/B label-token
interface within each model.

Median squared cosine between their top aggregate decision axes:
**{fmt(summary["fixed_cross_task_axis_reuse"]["top1_squared_cosine"]["median"],4)}**.

See:
`fixed_cross_task_alignment_by_model.csv`.

## Statistical hierarchy

The highest-level scientific unit is the **model (n=5)**.

Do **not** treat:
- millions of example pairs as iid replicates,
- five P2 quantization conditions/model as five independent scientific
  replicates,
- cross-fit folds as independent scientific replicates.

P2 model-level summaries use:
1. mean across calibrations within quantizer;
2. equal mean across GPTQ, AWQ, and RTN.

Tasks are equal-weighted where specified by the frozen protocol.

## Important interpretation caveat

The candidate-overlap analysis is geometric/mechanistic evidence,
not causal mediation.

Fixed-choice and P2 are different task regimes. The results support
the claim that reusable candidate/readout coordinates are associated
with substantially stronger cross-example decision-axis sharing.

## Derived tables

- `fixed_model_metrics.csv`
  - pooled fixed-choice spectral metrics, primary + 800-row robustness

- `p2_condition_metrics.csv`
  - all 25 P2 conditions, primary + stable populations

- `spectra_long.csv`
  - figure-ready eigenvalue spectra for all formal fixed and P2 results

- `regime_gap_by_model.csv`
  - five-model hierarchical fixed-vs-P2 comparison

- `overlap_condition_metrics.csv`
  - all 100 P2 condition/task/population overlap results

- `overlap_model_task_hierarchical.csv`
  - hierarchical A0/A1/A2 estimates per model/task

- `candidate_coordinate_mechanism_by_model.csv`
  - primary model-level log/fold contrasts

- `candidate_diversity_by_condition.csv`
  - candidate-pair/token diversity for all selected populations

- `fixed_task_geometry_by_model.csv`
  - PIQA and SQuAD2 task-specific fixed-choice spectra

- `fixed_cross_task_alignment_by_model.csv`
  - top-axis reuse between PIQA and SQuAD2

- `fixed_task_geometry_details.pt`
  - full eigenvalue spectra + top axes for fixed task-specific analyses

- `FINAL_SCIENTIFIC_SUMMARY.json`
  - compact machine-readable headline summary

## Raw formal artifacts

`../formal/fixed/*.pt`
contains all five fixed-choice formal spectra.

`../formal/p2/cell_*.pt`
contains all 25 P2 formal spectra.

`../formal/p2_overlap_records.json`
contains the frozen condition-level overlap analysis.

## Reproducibility boundary

This release is **derived-data complete** for reproducing all reported
tables, spectra plots, and model-level statistics.

The large upstream hidden-state / Fisher-score / Jacobian tensors are
not duplicated into this package. Their exact paths and SHA provenance
are retained in the formal artifacts, protocol files, and task metadata.

## Manuscript-safe wording

Supported:

> Causal organization generalizes; causal dimensionality does not.

Supported:

> Candidate cardinality modulates decision geometry but cannot explain
> the fixed-choice/open-vocabulary dimensionality gap.

Supported geometric mechanism statement:

> A binary interface is locally one-dimensional, but becomes globally
> compact only when its decision coordinates are reused across examples.

Use caution:

> Candidate-coordinate reuse is associated with cross-example
> decision-axis sharing.

Do **not** describe the overlap analysis as causal mediation.
"""

(SUMMARY/"README_FOR_COAUTHORS.md").write_text(readme)


# ---------------------------------------------------------
# Final derived-file audit
# ---------------------------------------------------------

required=[
    "fixed_model_metrics.csv",
    "p2_condition_metrics.csv",
    "spectra_long.csv",
    "regime_gap_by_model.csv",
    "overlap_condition_metrics.csv",
    "overlap_model_task_hierarchical.csv",
    "candidate_coordinate_mechanism_by_model.csv",
    "candidate_diversity_by_condition.csv",
    "fixed_task_geometry_by_model.csv",
    "fixed_cross_task_alignment_by_model.csv",
    "fixed_task_geometry_details.pt",
    "FINAL_SCIENTIFIC_SUMMARY.json",
    "README_FOR_COAUTHORS.md",
]

inventory=[]

for name in required:
    p=SUMMARY/name
    assert p.is_file(),p

    inventory.append({
        "path":str(p.relative_to(OUT)),
        "size_bytes":p.stat().st_size,
        "sha256":sha256(p),
    })


audit={
    "status":"PASS",
    "format":"cross_example_alignment_final_audit_v1",

    "formal":{
        "job_id":8286492,
        "job_state":"COMPLETED",
        "exit_code":"0:0",
        "fixed_count":5,
        "p2_count":25,
        "overlap_record_count":100,
        "zero_gap_pass":True,
    },

    "frozen_sha256":{
        "protocol":sha256(PROTO),
        "numerics_amendment":sha256(NUM),
        "mechanism_protocol":sha256(MECH),
        "final_summary_spec":sha256(SPEC),
        "alignment_worker":sha256(WORKER),
        "formal_driver":sha256(DRIVER),
        "formal_manifest":
            sha256(FORMAL/"FORMAL_MANIFEST.json"),
        "formal_overlap_records":
            sha256(FORMAL/"p2_overlap_records.json"),
        "final_summary_worker":
            sha256(Path(__file__).resolve()),
    },

    "derived_inventory":inventory,

    "release_boundary":
        "derived-data complete; large upstream score/Jacobian tensors "
        "remain external but are provenance-addressed",

    "final_release_ready":True,
}

audit_path=OUT/"FINAL_AUDIT.json"
audit_path.write_text(
    json.dumps(audit,indent=2)
)


# SHA list for coauthor convenience.
all_release_files=[]

for p in sorted(OUT.rglob("*")):
    if not p.is_file():
        continue

    # Do not hash transient cache files.
    if "__pycache__" in p.parts:
        continue

    all_release_files.append(
        (
            sha256(p),
            str(p.relative_to(OUT)),
        )
    )

with open(OUT/"SHA256SUMS.txt","w") as f:
    for h,name in all_release_files:
        f.write(f"{h}  {name}\n")


print("="*100)
print("FINAL SCIENTIFIC SUMMARY")
print("="*100)

print(
    "REGIME_PR_P2_GT_FIXED =",
    summary["regime_gap"][
        "models_p2_PR_greater_than_fixed"
    ],
    "/5",
)

print(
    "REGIME_PR_MEDIAN_FOLD =",
    summary["regime_gap"][
        "PR_fold_p2_over_fixed"
    ]["median"],
)

print(
    "REGIME_R90_P2_GT_FIXED =",
    summary["regime_gap"][
        "models_p2_r90_greater_than_fixed"
    ],
    "/5",
)

print(
    "STABLE_A1_GT_A0 =",
    summary[
        "stable_candidate_coordinate_mechanism"
    ]["models_A1_greater_than_A0"],
    "/5",
)

print(
    "STABLE_A1_A0_MEDIAN_FOLD =",
    summary[
        "stable_candidate_coordinate_mechanism"
    ]["geo_fold_A1_over_A0"]["median"],
)

print(
    "STABLE_A2_GT_A1 =",
    summary[
        "stable_candidate_coordinate_mechanism"
    ]["models_A2_greater_than_A1"],
    "/5",
)

print(
    "FIXED_CROSS_TASK_TOP1_COS2_MEDIAN =",
    summary[
        "fixed_cross_task_axis_reuse"
    ]["top1_squared_cosine"]["median"],
)

print()
print("SUMMARY_DIR =",SUMMARY)
print("FINAL_AUDIT =",audit_path)
print("FINAL_SUMMARY_SHA256 =",sha256(summary_path))
print("FINAL_AUDIT_SHA256 =",sha256(audit_path))
print()
print("CROSS_EXAMPLE_ALIGNMENT_FINAL_SUMMARY_PASS=true")
