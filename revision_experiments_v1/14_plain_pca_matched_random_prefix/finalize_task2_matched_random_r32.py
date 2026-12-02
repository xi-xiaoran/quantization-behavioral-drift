#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math

import numpy as np
import torch


ROOT=Path("/path/to/root")
WS=ROOT/"workspace"
REV=WS/"revision_experiments_v1"

CAN=REV/"11_plain_pca_complete_spectrum"
NEW=REV/"14_plain_pca_matched_random_prefix"

FINAL=(
    NEW/"final_release"/
    "task2_matched_random_r32_v1_FINAL_20260923"
)

FINAL.mkdir(
    parents=True,
    exist_ok=True,
)

REG=CAN/"PLAIN_PCA_COMPLETE_CAUSAL_REGISTRY.tsv"

SEEDS=[1701,1702,1703]

FIXED_TASKS=[
    "arc_challenge",
    "squad2_answerability",
    "truthfulqa_mc",
    "hellaswag",
    "piqa",
]

OPEN_TASKS=[
    "lambada",
    "triviaqa",
    "gsm8k",
]


def sha256(p):
    h=hashlib.sha256()

    with Path(p).open("rb") as f:
        for b in iter(
            lambda:f.read(1024*1024),
            b"",
        ):
            h.update(b)

    return h.hexdigest()


def rate(num,den):
    return (
        float(num)/float(den)
        if den else float("nan")
    )


def arr(x,dtype=None):
    if torch.is_tensor(x):
        x=x.detach().cpu().numpy()

    x=np.asarray(x)

    if dtype is not None:
        x=x.astype(dtype)

    return x


def write_csv(path,rows,fields=None):
    path=Path(path)

    if not rows:
        raise RuntimeError(
            f"refusing empty CSV {path}"
        )

    if fields is None:
        fields=list(rows[0].keys())

    with path.open(
        "w",
        newline="",
    ) as f:
        w=csv.DictWriter(
            f,
            fieldnames=fields,
        )

        w.writeheader()

        for r in rows:
            w.writerow(r)


def qtile(x,q):
    x=np.asarray(x,dtype=float)

    if len(x)==0:
        return 0.0

    return float(np.quantile(x,q))


with REG.open(newline="") as f:
    registry={
        int(r["array_id"]):r
        for r in csv.DictReader(
            f,
            delimiter="\t",
        )
    }

if sorted(registry)!=list(range(50)):
    raise RuntimeError(
        "registry is not exactly array_id 0..49"
    )


# ============================================================
# Completion sentinel audit
# ============================================================

missing_done=[]

for seed in SEEDS:
    for cell in range(50):

        p=(
            NEW/"completion"/
            f"cell_{cell}_seed_{seed}.done"
        )

        if not p.is_file():
            missing_done.append(
                [cell,seed]
            )

if missing_done:
    raise RuntimeError(
        f"missing completion sentinels: "
        f"{missing_done}"
    )


task_rows=[]
norm_abs_all=[]
norm_rel_all=[]

derived_seed_map={}

ordered_contract={}

payload_count_by_seed={
    s:0 for s in SEEDS
}

filtered_task_count=0
raw_flip_total=0
canonical_flip_total=0

max_canonical_norm_abs_drift=0.0
max_canonical_norm_rel_drift=0.0


# ============================================================
# Full payload audit
# ============================================================

for seed in SEEDS:

    for cell in range(50):

        r=registry[cell]

        regime=r["regime"]
        qz=r["quantizer"]
        cid=r["condition_id"]
        model=r["model_tag"]
        layer=int(r["layer"])

        tasks=(
            FIXED_TASKS
            if regime=="fixed_choice"
            else OPEN_TASKS
        )

        for task in tasks:

            p=(
                NEW/f"seed_{seed}"/
                "causal/full"/
                regime/qz/cid/
                f"layer_{layer}"/
                task/"causal.pt"
            )

            cp=(
                CAN/"causal/full"/
                regime/qz/cid/
                f"layer_{layer}"/
                task/"causal.pt"
            )

            if not p.is_file():
                raise RuntimeError(
                    f"missing Task2 payload {p}"
                )

            if not cp.is_file():
                raise RuntimeError(
                    f"missing canonical payload {cp}"
                )

            z=torch.load(
                p,
                map_location="cpu",
                weights_only=False,
            )

            c=torch.load(
                cp,
                map_location="cpu",
                weights_only=False,
            )

            payload_count_by_seed[seed]+=1

            # --------------------------------------------
            # Static scientific identity
            # --------------------------------------------

            if z.get("format") != (
                "plain_pca_complete_matched_random_r32_v1"
            ):
                raise RuntimeError(
                    f"bad format {p}: "
                    f"{z.get('format')}"
                )

            if int(z["random_control_rank"])!=32:
                raise RuntimeError(
                    f"bad rank {p}"
                )

            if int(z["random_seed"])!=seed:
                raise RuntimeError(
                    f"seed drift {p}"
                )

            if z["regime"]!=regime:
                raise RuntimeError(
                    f"regime drift {p}"
                )

            if z["condition_id"]!=cid:
                raise RuntimeError(
                    f"condition drift {p}"
                )

            if z["model_tag"]!=model:
                raise RuntimeError(
                    f"model drift {p}"
                )

            if int(z["layer"])!=layer:
                raise RuntimeError(
                    f"layer drift {p}"
                )

            if z["task"]!=task:
                raise RuntimeError(
                    f"task drift {p}"
                )

            # --------------------------------------------
            # Canonical provenance
            # --------------------------------------------

            if z["row_ids"]!=c["row_ids"]:
                raise RuntimeError(
                    f"row-id drift {p}"
                )

            if not torch.equal(
                z["fp_pred"],
                c["fp_pred"],
            ):
                raise RuntimeError(
                    f"FP baseline drift {p}"
                )

            if not torch.equal(
                z["q_pred"],
                c["q_pred"],
            ):
                raise RuntimeError(
                    f"Q baseline drift {p}"
                )

            if not torch.equal(
                z["flip_row_indices"],
                c["flip_row_indices"],
            ):
                raise RuntimeError(
                    f"canonical flip drift {p}"
                )

            actual_cp_sha=sha256(cp)

            if (
                z["canonical_module11_payload_sha256"]
                != actual_cp_sha
            ):
                raise RuntimeError(
                    f"canonical SHA drift {p}"
                )

            if "rank32" not in c["method_names"]:
                raise RuntimeError(
                    f"canonical rank32 absent {cp}"
                )

            cj=c["method_names"].index(
                "rank32"
            )

            celig=(
                c["method_eligible"][:,cj]
                .bool()
            )

            zelig=(
                z["method_eligible"][:,0]
                .bool()
            )

            if not torch.equal(
                celig,
                zelig,
            ):
                raise RuntimeError(
                    f"rank32 eligibility drift {p}"
                )

            # --------------------------------------------
            # Evaluation population
            # --------------------------------------------

            n=len(z["row_ids"])

            canonical_eval=torch.zeros(
                n,
                dtype=torch.bool,
            )

            canonical_eval[
                c["flip_row_indices"].long()
            ]=True

            eval_expected=(
                canonical_eval
                & celig
            )

            eval_mask=(
                z["evaluation_mask"]
                .bool()
            )

            if not torch.equal(
                eval_mask,
                eval_expected,
            ):
                raise RuntimeError(
                    f"evaluation-mask drift {p}"
                )

            if not torch.equal(
                z["canonical_evaluation_mask"].bool(),
                canonical_eval,
            ):
                raise RuntimeError(
                    f"canonical-mask storage drift {p}"
                )

            # Count canonical replay filtering descriptively.
            fp=arr(c["fp_pred"])
            qp=arr(c["q_pred"])

            raw_flips=int(
                np.sum(fp!=qp)
            )

            canonical_flips=int(
                len(c["flip_row_indices"])
            )

            raw_flip_total += raw_flips
            canonical_flip_total += canonical_flips

            if raw_flips != canonical_flips:
                filtered_task_count += 1

            # --------------------------------------------
            # Same-row causal outcome contract
            # --------------------------------------------

            fwd=z["forward_success"].bool()
            rev=z["reverse_success"].bool()
            bi=z["bidirectional_success"].bool()

            if not torch.equal(
                bi,
                fwd & rev,
            ):
                raise RuntimeError(
                    f"bidirectional != same-row AND {p}"
                )

            ofwd=(
                z["ordered_rank32_forward_success"]
                .bool()
            )

            orev=(
                z["ordered_rank32_reverse_success"]
                .bool()
            )

            obi=(
                z["ordered_rank32_bidirectional_success"]
                .bool()
            )

            if not torch.equal(
                obi,
                ofwd & orev,
            ):
                raise RuntimeError(
                    f"ordered bidirectional contract "
                    f"failure {p}"
                )

            # Recompute ordered flags from canonical predictions.
            oq=(
                c["q_patched_pred"][:,cj]
            )

            of=(
                c["fp_patched_pred"][:,cj]
            )

            if not torch.equal(
                ofwd,
                oq==c["fp_pred"],
            ):
                raise RuntimeError(
                    f"ordered forward drift {p}"
                )

            if not torch.equal(
                orev,
                of==c["q_pred"],
            ):
                raise RuntimeError(
                    f"ordered reverse drift {p}"
                )

            # --------------------------------------------
            # Norm audit
            # --------------------------------------------

            nm=z["norm_match_audit"]

            if not bool(nm["pass"]):
                raise RuntimeError(
                    f"stored norm audit FAIL {p}"
                )

            zero_eval=int(
                (
                    z["zero_target"].bool()
                    & eval_mask
                ).sum()
            )

            deg_eval=int(
                (
                    z["degenerate_random"].bool()
                    & eval_mask
                ).sum()
            )

            if zero_eval!=0:
                raise RuntimeError(
                    f"zero target in eval population {p}"
                )

            if deg_eval!=0:
                raise RuntimeError(
                    f"degenerate random row {p}"
                )

            ae=arr(
                z["norm_abs_error"][eval_mask],
                float,
            )

            re=arr(
                z["norm_rel_error"][eval_mask],
                float,
            )

            if not np.all(
                np.isfinite(ae)
            ):
                raise RuntimeError(
                    f"nonfinite abs norm errors {p}"
                )

            if not np.all(
                np.isfinite(re)
            ):
                raise RuntimeError(
                    f"nonfinite rel norm errors {p}"
                )

            norm_abs_all.append(ae)
            norm_rel_all.append(re)

            max_canonical_norm_abs_drift=max(
                max_canonical_norm_abs_drift,
                float(
                    z[
                        "canonical_target_norm_max_abs_drift"
                    ]
                ),
            )

            max_canonical_norm_rel_drift=max(
                max_canonical_norm_rel_drift,
                float(
                    z[
                        "canonical_target_norm_max_rel_drift"
                    ]
                ),
            )

            # --------------------------------------------
            # Random-subspace seed audit
            # --------------------------------------------

            folds=(
                z.get("baseline_fold_ids")
                if regime=="fixed_choice"
                else z.get(
                    "baseline_analysis_folds"
                )
            )

            folds=np.asarray(
                folds,
                dtype=int,
            )

            dseed=arr(
                z["derived_random_seed_by_row"],
                np.int64,
            )

            elig_np=arr(
                zelig,
                bool,
            )

            for fold in sorted(
                set(folds.tolist())
            ):
                m=(
                    (folds==fold)
                    & elig_np
                )

                vals=np.unique(
                    dseed[m]
                )

                vals=vals[
                    vals>=0
                ]

                if len(vals)!=1:
                    raise RuntimeError(
                        f"random subspace not fixed "
                        f"per cell/fold/seed: "
                        f"cell={cell} fold={fold} "
                        f"seed={seed} vals={vals}"
                    )

                derived_seed_map[
                    (cell,fold,seed)
                ]=int(vals[0])

            # --------------------------------------------
            # Counts
            # --------------------------------------------

            den=int(
                eval_mask.sum()
            )

            rf=int(
                (fwd & eval_mask).sum()
            )

            rrn=int(
                (rev & eval_mask).sum()
            )

            rb=int(
                (bi & eval_mask).sum()
            )

            ofn=int(
                (ofwd & eval_mask).sum()
            )

            orn=int(
                (orev & eval_mask).sum()
            )

            obn=int(
                (obi & eval_mask).sum()
            )

            stored=z["audit_counts"]

            expected_counts={
                "evaluation_n":den,
                "forward_success_eval":rf,
                "reverse_success_eval":rrn,
                "bidirectional_success_eval":rb,
                "ordered_forward_success_eval":ofn,
                "ordered_reverse_success_eval":orn,
                "ordered_bidirectional_success_eval":obn,
            }

            for k,v in expected_counts.items():
                if int(stored[k])!=v:
                    raise RuntimeError(
                        f"audit-count drift {k} "
                        f"{stored[k]} != {v}: {p}"
                    )

            # Ordered result must be identical across random seeds.
            okey=(cell,task)

            oval=(
                den,
                ofn,
                orn,
                obn,
            )

            if okey in ordered_contract:
                if ordered_contract[okey]!=oval:
                    raise RuntimeError(
                        f"ordered outcome changed across "
                        f"random seeds: {okey}"
                    )
            else:
                ordered_contract[okey]=oval

            task_rows.append({
                "seed":seed,
                "cell":cell,
                "regime":regime,
                "quantizer":qz,
                "condition_id":cid,
                "model_tag":model,
                "layer":layer,
                "task":task,

                "rows":n,
                "evaluation_n":den,

                "random_forward_num":rf,
                "random_reverse_num":rrn,
                "random_bidirectional_num":rb,

                "random_forward_rate":
                    rate(rf,den),
                "random_reverse_rate":
                    rate(rrn,den),
                "random_bidirectional_rate":
                    rate(rb,den),

                "ordered_forward_num":ofn,
                "ordered_reverse_num":orn,
                "ordered_bidirectional_num":obn,

                "ordered_forward_rate":
                    rate(ofn,den),
                "ordered_reverse_rate":
                    rate(orn,den),
                "ordered_bidirectional_rate":
                    rate(obn,den),

                "ordered_minus_random_forward":
                    rate(ofn,den)-rate(rf,den),

                "ordered_minus_random_reverse":
                    rate(orn,den)-rate(rrn,den),

                "ordered_minus_random_bidirectional":
                    rate(obn,den)-rate(rb,den),

                "norm_max_abs":
                    float(ae.max())
                    if len(ae) else 0.0,

                "norm_median_abs":
                    qtile(ae,0.5),

                "norm_p99_abs":
                    qtile(ae,0.99),

                "norm_max_rel":
                    float(re.max())
                    if len(re) else 0.0,

                "norm_median_rel":
                    qtile(re,0.5),

                "norm_p99_rel":
                    qtile(re,0.99),

                "canonical_payload_sha256":
                    actual_cp_sha,

                "task2_payload_sha256":
                    sha256(p),
            })


# Expected:
# fixed: 25*5=125 payloads/seed
# open:  25*3=75 payloads/seed
# total = 200 payloads/seed = 600.
if payload_count_by_seed != {
    1701:200,
    1702:200,
    1703:200,
}:
    raise RuntimeError(
        f"payload counts wrong: "
        f"{payload_count_by_seed}"
    )

if len(task_rows)!=600:
    raise RuntimeError(
        f"expected 600 task rows, got "
        f"{len(task_rows)}"
    )


# ============================================================
# Verify random derived seeds differ across scientific seeds
# ============================================================

for cell in range(50):

    folds=sorted({
        k[1]
        for k in derived_seed_map
        if k[0]==cell
    })

    for fold in folds:

        vals=[]

        for seed in SEEDS:
            k=(cell,fold,seed)

            if k not in derived_seed_map:
                raise RuntimeError(
                    f"missing derived seed "
                    f"{k}"
                )

            vals.append(
                derived_seed_map[k]
            )

        if len(set(vals))!=3:
            raise RuntimeError(
                f"scientific random seeds do not "
                f"produce distinct subspaces "
                f"cell={cell} fold={fold}: "
                f"{vals}"
            )


# ============================================================
# Per-condition × seed aggregation
# ============================================================

cs_groups=defaultdict(list)

for r in task_rows:
    cs_groups[
        (r["seed"],r["cell"])
    ].append(r)

condition_seed_rows=[]

for (seed,cell),rows in sorted(
    cs_groups.items()
):

    first=rows[0]

    den=sum(
        x["evaluation_n"]
        for x in rows
    )

    rec={
        "seed":seed,
        "cell":cell,
        "regime":first["regime"],
        "quantizer":first["quantizer"],
        "condition_id":
            first["condition_id"],
        "model_tag":
            first["model_tag"],
        "layer":
            first["layer"],
        "task_count":len(rows),
        "evaluation_n":den,
    }

    for direction in [
        "forward",
        "reverse",
        "bidirectional",
    ]:

        rn=sum(
            x[f"random_{direction}_num"]
            for x in rows
        )

        on=sum(
            x[f"ordered_{direction}_num"]
            for x in rows
        )

        rec[
            f"random_{direction}_num"
        ]=rn

        rec[
            f"random_{direction}_rate"
        ]=rate(rn,den)

        rec[
            f"ordered_{direction}_num"
        ]=on

        rec[
            f"ordered_{direction}_rate"
        ]=rate(on,den)

        rec[
            f"ordered_minus_random_{direction}"
        ]=(
            rate(on,den)
            - rate(rn,den)
        )

    condition_seed_rows.append(rec)


if len(condition_seed_rows)!=150:
    raise RuntimeError(
        "expected 150 condition×seed rows, "
        f"got {len(condition_seed_rows)}"
    )


# ============================================================
# Per-condition, averaged across 3 random seeds
# ============================================================

c_groups=defaultdict(list)

for r in condition_seed_rows:
    c_groups[
        r["cell"]
    ].append(r)

condition_rows=[]

for cell,rows in sorted(
    c_groups.items()
):

    if sorted(
        x["seed"] for x in rows
    ) != SEEDS:
        raise RuntimeError(
            f"condition missing seeds cell={cell}"
        )

    first=rows[0]

    # denominator and ordered outcomes must be invariant.
    for x in rows[1:]:
        if x["evaluation_n"] != first["evaluation_n"]:
            raise RuntimeError(
                f"denominator changes across seeds "
                f"cell={cell}"
            )

        for d in [
            "forward",
            "reverse",
            "bidirectional",
        ]:
            if (
                x[f"ordered_{d}_num"]
                != first[f"ordered_{d}_num"]
            ):
                raise RuntimeError(
                    f"ordered numerator changes "
                    f"cell={cell} direction={d}"
                )

    rec={
        "cell":cell,
        "regime":first["regime"],
        "quantizer":first["quantizer"],
        "condition_id":
            first["condition_id"],
        "model_tag":
            first["model_tag"],
        "layer":
            first["layer"],
        "evaluation_n":
            first["evaluation_n"],
    }

    for d in [
        "forward",
        "reverse",
        "bidirectional",
    ]:

        rv=np.asarray(
            [
                x[f"random_{d}_rate"]
                for x in rows
            ],
            dtype=float,
        )

        ordered=float(
            first[f"ordered_{d}_rate"]
        )

        rec[
            f"random_{d}_mean"
        ]=float(rv.mean())

        rec[
            f"random_{d}_sd"
        ]=float(
            rv.std(ddof=1)
        )

        rec[
            f"random_{d}_min"
        ]=float(rv.min())

        rec[
            f"random_{d}_max"
        ]=float(rv.max())

        rec[
            f"ordered_{d}_rate"
        ]=ordered

        rec[
            f"ordered_minus_random_{d}_mean"
        ]=float(
            ordered-rv.mean()
        )

    condition_rows.append(rec)


# ============================================================
# Model-balanced summaries
#
# Within each seed/regime/model:
#   equal-weight mean over quantization conditions.
#
# Headline:
#   equal-weight mean over models.
#
# We ALSO retain micro-pooled and condition-macro numbers so the
# aggregation is completely transparent.
# ============================================================

ms_groups=defaultdict(list)

for r in condition_seed_rows:
    ms_groups[
        (
            r["seed"],
            r["regime"],
            r["model_tag"],
        )
    ].append(r)

model_seed_rows=[]

for key,rows in sorted(
    ms_groups.items()
):

    seed,regime,model=key

    rec={
        "seed":seed,
        "regime":regime,
        "model_tag":model,
        "condition_count":len(rows),
        "evaluation_n":
            sum(x["evaluation_n"] for x in rows),
    }

    for d in [
        "forward",
        "reverse",
        "bidirectional",
    ]:

        rr=np.asarray(
            [
                x[f"random_{d}_rate"]
                for x in rows
            ],
            dtype=float,
        )

        oo=np.asarray(
            [
                x[f"ordered_{d}_rate"]
                for x in rows
            ],
            dtype=float,
        )

        rec[
            f"random_{d}_condition_macro"
        ]=float(rr.mean())

        rec[
            f"ordered_{d}_condition_macro"
        ]=float(oo.mean())

    model_seed_rows.append(rec)


headline_seed_rows=[]

for seed in SEEDS:
    for regime in [
        "fixed_choice",
        "open_vocab",
    ]:

        cond=[
            x for x in condition_seed_rows
            if x["seed"]==seed
            and x["regime"]==regime
        ]

        models=[
            x for x in model_seed_rows
            if x["seed"]==seed
            and x["regime"]==regime
        ]

        if len(models)!=5:
            raise RuntimeError(
                f"expected 5 models "
                f"seed={seed} regime={regime}, "
                f"got {len(models)}"
            )

        den=sum(
            x["evaluation_n"]
            for x in cond
        )

        rec={
            "seed":seed,
            "regime":regime,
            "model_count":len(models),
            "condition_count":len(cond),
            "evaluation_n":den,
        }

        for d in [
            "forward",
            "reverse",
            "bidirectional",
        ]:

            random_mb=float(np.mean([
                x[
                    f"random_{d}_condition_macro"
                ]
                for x in models
            ]))

            ordered_mb=float(np.mean([
                x[
                    f"ordered_{d}_condition_macro"
                ]
                for x in models
            ]))

            random_cm=float(np.mean([
                x[f"random_{d}_rate"]
                for x in cond
            ]))

            ordered_cm=float(np.mean([
                x[f"ordered_{d}_rate"]
                for x in cond
            ]))

            random_num=sum(
                x[f"random_{d}_num"]
                for x in cond
            )

            ordered_num=sum(
                x[f"ordered_{d}_num"]
                for x in cond
            )

            rec[
                f"random_{d}_model_balanced"
            ]=random_mb

            rec[
                f"ordered_{d}_model_balanced"
            ]=ordered_mb

            rec[
                f"ordered_minus_random_{d}_model_balanced"
            ]=ordered_mb-random_mb

            rec[
                f"random_{d}_condition_macro"
            ]=random_cm

            rec[
                f"ordered_{d}_condition_macro"
            ]=ordered_cm

            rec[
                f"random_{d}_micro"
            ]=rate(random_num,den)

            rec[
                f"ordered_{d}_micro"
            ]=rate(ordered_num,den)

        headline_seed_rows.append(rec)


headline_rows=[]

for regime in [
    "fixed_choice",
    "open_vocab",
]:

    rows=[
        x for x in headline_seed_rows
        if x["regime"]==regime
    ]

    if sorted(
        x["seed"] for x in rows
    ) != SEEDS:
        raise RuntimeError(
            f"headline seed coverage failure "
            f"{regime}"
        )

    for d in [
        "forward",
        "reverse",
        "bidirectional",
    ]:

        rnd=np.asarray(
            [
                x[
                    f"random_{d}_model_balanced"
                ]
                for x in rows
            ],
            dtype=float,
        )

        ordv=np.asarray(
            [
                x[
                    f"ordered_{d}_model_balanced"
                ]
                for x in rows
            ],
            dtype=float,
        )

        micro_r=np.asarray(
            [
                x[
                    f"random_{d}_micro"
                ]
                for x in rows
            ],
            dtype=float,
        )

        micro_o=np.asarray(
            [
                x[
                    f"ordered_{d}_micro"
                ]
                for x in rows
            ],
            dtype=float,
        )

        cm_r=np.asarray(
            [
                x[
                    f"random_{d}_condition_macro"
                ]
                for x in rows
            ],
            dtype=float,
        )

        cm_o=np.asarray(
            [
                x[
                    f"ordered_{d}_condition_macro"
                ]
                for x in rows
            ],
            dtype=float,
        )

        headline_rows.append({
            "regime":regime,
            "direction":d,

            "ordered_model_balanced":
                float(ordv.mean()),

            "random_model_balanced_mean":
                float(rnd.mean()),

            "random_model_balanced_sd":
                float(rnd.std(ddof=1)),

            "ordered_minus_random_model_balanced":
                float(
                    ordv.mean()
                    -rnd.mean()
                ),

            "ordered_condition_macro":
                float(cm_o.mean()),

            "random_condition_macro_mean":
                float(cm_r.mean()),

            "random_condition_macro_sd":
                float(cm_r.std(ddof=1)),

            "ordered_micro":
                float(micro_o.mean()),

            "random_micro_mean":
                float(micro_r.mean()),

            "random_micro_sd":
                float(micro_r.std(ddof=1)),
        })


# ============================================================
# Global norm audit
# ============================================================

all_abs=np.concatenate(
    norm_abs_all
) if norm_abs_all else np.array([])

all_rel=np.concatenate(
    norm_rel_all
) if norm_rel_all else np.array([])


audit={
    "task":
        "complete-PCA matched-random r32 control",

    "rank":32,

    "scientific_random_seeds":
        SEEDS,

    "registry_cells":50,

    "completion_sentinels":150,

    "task_payloads_total":
        len(task_rows),

    "task_payloads_by_seed":
        payload_count_by_seed,

    "expected_task_payloads":
        600,

    "fixed_tasks":
        FIXED_TASKS,

    "open_vocab_tasks":
        OPEN_TASKS,

    "canonical_population":{
        "raw_natural_flips_total":
            int(raw_flip_total),

        "canonical_flips_total":
            int(canonical_flip_total),

        "removed_by_canonical_replay_filter":
            int(
                raw_flip_total
                -canonical_flip_total
            ),

        "filtered_task_instances_per_seed":
            int(filtered_task_count/3),

        "note":
            "Canonical Module-11 flip population is "
            "authoritative. Mistral-7B AWQ filtered "
            "populations are preserved exactly.",
    },

    "random_subspace":{
        "space":
            "rank-32 subspace inside current "
            "fold-local complete PCA span",

        "fixed_per":
            "condition/fold/seed",

        "distinct_across_three_scientific_seeds":
            True,
    },

    "bidirectional_definition":
        "same-row forward_success AND reverse_success",

    "norm_match":{
        "evaluation_rows_across_all_seed_payloads":
            int(len(all_abs)),

        "max_abs_error":
            float(all_abs.max())
            if len(all_abs) else 0.0,

        "median_abs_error":
            qtile(all_abs,0.5),

        "p99_abs_error":
            qtile(all_abs,0.99),

        "max_rel_error":
            float(all_rel.max())
            if len(all_rel) else 0.0,

        "median_rel_error":
            qtile(all_rel,0.5),

        "p99_rel_error":
            qtile(all_rel,0.99),

        "zero_target_eval_rows":0,
        "degenerate_random_eval_rows":0,

        "max_canonical_target_norm_abs_drift":
            max_canonical_norm_abs_drift,

        "max_canonical_target_norm_rel_drift":
            max_canonical_norm_rel_drift,
    },

    "audits":{
        "completion_150_of_150":True,
        "payload_count_600":True,
        "canonical_row_ids":True,
        "canonical_fp_q_baselines":True,
        "canonical_flip_populations":True,
        "canonical_rank32_eligibility":True,
        "canonical_payload_sha256":True,
        "ordered_rank32_outcomes_seed_invariant":True,
        "random_subspace_fixed_per_condition_fold_seed":True,
        "random_subspace_seed_distinctness":True,
        "rowwise_norm_matching":True,
        "same_row_bidirectional_intersection":True,
    },

    "overall_pass":True,
}


# ============================================================
# Write release tables
# ============================================================

write_csv(
    FINAL/"TASK2_PER_TASK.csv",
    task_rows,
)

write_csv(
    FINAL/"TASK2_PER_CONDITION_SEED.csv",
    condition_seed_rows,
)

write_csv(
    FINAL/"TASK2_PER_CONDITION.csv",
    condition_rows,
)

write_csv(
    FINAL/"TASK2_PER_MODEL_SEED.csv",
    model_seed_rows,
)

write_csv(
    FINAL/"TASK2_HEADLINE_SEED.csv",
    headline_seed_rows,
)

write_csv(
    FINAL/"TASK2_HEADLINE.csv",
    headline_rows,
)

(FINAL/"TASK2_AUDIT.json").write_text(
    json.dumps(
        audit,
        indent=2,
        sort_keys=True,
    )+"\n"
)


# Human-readable audit.
with (
    FINAL/"TASK2_AUDIT.txt"
).open("w") as f:

    f.write(
        "TASK2 MATCHED-RANDOM R32 FINAL AUDIT\n"
    )
    f.write("="*72+"\n")
    f.write("OVERALL PASS: TRUE\n")
    f.write("cells: 50\n")
    f.write("seeds: 3 (1701,1702,1703)\n")
    f.write("cell-seed executions: 150/150\n")
    f.write("task payloads: 600/600\n")
    f.write(
        "bidirectional: same-row "
        "forward AND reverse\n"
    )
    f.write(
        "canonical Module-11 population: "
        "exactly preserved\n"
    )
    f.write(
        "random subspace: rank32 inside "
        "fold-local complete PCA span\n"
    )
    f.write(
        "random subspace fixed per "
        "condition/fold/seed\n"
    )
    f.write(
        "row-wise norm matched to "
        "ordered rank32\n"
    )
    f.write("\nNorm audit\n")
    f.write(
        f"max abs: "
        f"{audit['norm_match']['max_abs_error']:.12g}\n"
    )
    f.write(
        f"median abs: "
        f"{audit['norm_match']['median_abs_error']:.12g}\n"
    )
    f.write(
        f"p99 abs: "
        f"{audit['norm_match']['p99_abs_error']:.12g}\n"
    )
    f.write(
        f"max rel: "
        f"{audit['norm_match']['max_rel_error']:.12g}\n"
    )
    f.write(
        f"median rel: "
        f"{audit['norm_match']['median_rel_error']:.12g}\n"
    )
    f.write(
        f"p99 rel: "
        f"{audit['norm_match']['p99_rel_error']:.12g}\n"
    )
    f.write(
        "zero-target eval rows: 0\n"
    )
    f.write(
        "degenerate-random eval rows: 0\n"
    )


# Human-readable headline.
with (
    FINAL/"TASK2_HEADLINE.txt"
).open("w") as f:

    f.write(
        "TASK2 ORDERED-R32 VS "
        "MATCHED-RANDOM-R32\n"
    )
    f.write("="*80+"\n")

    for r in headline_rows:
        f.write(
            f"{r['regime']:14s} "
            f"{r['direction']:13s} "
            f"ordered_MB="
            f"{r['ordered_model_balanced']:.6f} "
            f"random_MB="
            f"{r['random_model_balanced_mean']:.6f}"
            f" ± "
            f"{r['random_model_balanced_sd']:.6f} "
            f"delta="
            f"{r['ordered_minus_random_model_balanced']:.6f}"
            "\n"
        )


readme=f"""# Task 2 — Complete-PCA Matched-Random r32 Control

Finalized: 2026-09-23

## Scientific contract

- Rank: 32.
- Random scientific seeds: 1701, 1702, 1703.
- Evaluation population: exact canonical Module-11 population.
- Mistral-7B AWQ replay-filtered populations are preserved exactly.
- Random rank-32 subspace is sampled inside the current complete-PCA
  endpoint span and is fixed per condition/fold/seed.
- Each random patch is row-wise norm matched to that row's canonical
  ordered-r32 projection norm.
- Forward and reverse causal interventions use the same causal operators
  as Module 11.
- Bidirectional success is the same-row logical intersection:
  forward_success AND reverse_success.

## Execution

- 50 registry cells.
- 3 random seeds.
- 150/150 cell-seed executions complete.
- 600/600 task payloads audited.
- Overall audit: PASS.

## Tables

- TASK2_PER_TASK.csv
  One row per seed × condition × task.

- TASK2_PER_CONDITION_SEED.csv
  Task-pooled numerator/denominator for each seed × condition.

- TASK2_PER_CONDITION.csv
  Three-seed mean/SD for each condition.

- TASK2_PER_MODEL_SEED.csv
  Equal-condition mean within each model.

- TASK2_HEADLINE_SEED.csv
  Headline aggregates separately for each random seed.

- TASK2_HEADLINE.csv
  Final ordered-vs-random comparison.

## Headline aggregation

The release reports all three transparent aggregations:

1. model-balanced:
   equal-weight conditions within model, then equal-weight models;
2. condition-macro:
   equal-weight condition rates;
3. micro:
   pooled numerators / pooled denominators.

No min/product approximation is used for bidirectional success.
"""

(FINAL/"README.md").write_text(
    readme
)

print("="*80)
print("TASK2_FINAL_AGGREGATION_PASS=true")
print("payloads =",len(task_rows))
print("condition_seed_rows =",len(condition_seed_rows))
print()
print((FINAL/"TASK2_HEADLINE.txt").read_text())
print()
print((FINAL/"TASK2_AUDIT.txt").read_text())
