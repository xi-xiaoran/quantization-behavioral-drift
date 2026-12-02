#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path("/path/to/root")
WS=ROOT/"workspace"
REV=WS/"revision_experiments_v1"
CAN=REV/"11_plain_pca_complete_spectrum"
THIS=REV/"14_plain_pca_matched_random_prefix"

REF=THIS/"source_snapshot/plain_pca_complete_causal_authoritative_v5_REFERENCE.py"

spec=importlib.util.spec_from_file_location("pcsp_v5_reference",REF)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

RANK=32
EPS=1e-12

_parser=argparse.ArgumentParser()
_parser.add_argument("--array-id",type=int,required=True)
_parser.add_argument("--random-seed",type=int,required=True)
_args=_parser.parse_args()

ARRAY_ID=int(_args.array_id)
BASE_SEED=int(_args.random_seed)

if BASE_SEED not in {1701,1702,1703}:
    raise RuntimeError(
        f"unapproved random seed {BASE_SEED}; "
        "frozen seeds are 1701,1702,1703"
    )

# ------------------------------------------------------------------
# Resolve the canonical registry row now, so model identity becomes
# part of deterministic random-subspace generation.
# ------------------------------------------------------------------
with (CAN/"PLAIN_PCA_COMPLETE_CAUSAL_REGISTRY.tsv").open(newline="") as f:
    rr=list(csv.DictReader(f,delimiter="\t"))

hits=[r for r in rr if int(r["array_id"])==ARRAY_ID]

if len(hits)!=1:
    raise RuntimeError(f"registry lookup failed array_id={ARRAY_ID}")

REGROW=hits[0]
MODEL=REGROW["model_tag"]
QUANTIZER=REGROW["quantizer"]
CONDITION_ID=REGROW["condition_id"]

# ------------------------------------------------------------------
# Preserve canonical inputs, redirect ONLY outputs.
# ------------------------------------------------------------------
OUTMOD=THIS/f"seed_{BASE_SEED}"

base.MOD=OUTMOD
base.REG=CAN/"PLAIN_PCA_COMPLETE_CAUSAL_REGISTRY.tsv"
base.SPEC=CAN/"protocol/PLAIN_PCA_COMPLETE_SPECTRUM_SPEC_v1.json"

# We execute exactly one scientific method.
base.FULL_METHODS=["rank32"]
base.SMOKE_METHODS=["rank32"]

ORIG_PROJECTION=base.projection
ORIG_SAVE_TORCH=base.save_torch

# ------------------------------------------------------------------
# Canonical basis loader: inputs always come from Module 11.
# ------------------------------------------------------------------
def canonical_basis_paths(regime,model):
    complete=(
        CAN/"bases"/regime/
        f"fp__{model}"/"bases.pt"
    )

    old=(
        REV/"02_plain_pca/bases/full"/regime/
        f"fp__{model}"/"bases.pt"
    )

    return complete,old

base.basis_paths=canonical_basis_paths


def stable_seed(*parts):
    s="|".join(str(x) for x in parts)
    h=hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:8],"big") % (2**63-1)


class RandomMatchedBasis:
    def __init__(
        self,
        random_basis,
        ordered_basis,
        regime,
        layer,
        fold,
        derived_seed,
        endpoint_rank,
    ):
        self.random_basis=random_basis
        self.ordered_basis=ordered_basis
        self.regime=regime
        self.layer=int(layer)
        self.fold=int(fold)
        self.derived_seed=int(derived_seed)
        self.endpoint_rank=int(endpoint_rank)


_BASIS_CACHE={}
_PATCH_AUDIT=[]


def random_get_basis(
    complete_basis,
    old_basis,
    regime,
    layer,
    fold,
    method,
):
    if method!="rank32":
        raise RuntimeError(
            f"Task2 only permits rank32, got {method}"
        )

    z=complete_basis["folds"][str(fold)]
    Bfull=z["basis"].float().contiguous()
    k=int(z["endpoint_rank"])

    if k<RANK:
        return None,k,False

    key=(
        id(complete_basis),
        regime,
        QUANTIZER,
        CONDITION_ID,
        MODEL,
        int(layer),
        int(fold),
        BASE_SEED,
    )

    if key not in _BASIS_CACHE:
        d=int(Bfull.shape[0])

        ds=stable_seed(
            "complete-pca-random-prefix-v1",
            BASE_SEED,
            regime,
            QUANTIZER,
            CONDITION_ID,
            MODEL,
            int(layer),
            int(fold),
        )

        g=torch.Generator(device="cpu")
        g.manual_seed(ds)

        # Random 32-dim coefficient subspace inside the complete
        # PCA span.
        G=torch.randn(
            (k,RANK),
            generator=g,
            dtype=torch.float64,
        )

        R,_=torch.linalg.qr(
            G,
            mode="reduced",
        )

        # Because Bfull is an SVD/PCA basis, this product lies
        # exactly inside span(Bfull). QR only orthonormalizes the
        # resulting 32 vectors and preserves that span.
        U0=Bfull.double() @ R
        U,_=torch.linalg.qr(
            U0,
            mode="reduced",
        )

        U=U.float().contiguous()
        Bord=Bfull[:,:RANK].float().contiguous()

        gram=U.double().T@U.double()
        I=torch.eye(RANK,dtype=torch.float64)
        orth_err=float((gram-I).abs().max())

        if orth_err>1e-5:
            raise RuntimeError(
                f"random basis orthogonality failure "
                f"{regime} {MODEL} L{layer} F{fold}: "
                f"{orth_err}"
            )

        _BASIS_CACHE[key]=RandomMatchedBasis(
            random_basis=U,
            ordered_basis=Bord,
            regime=regime,
            layer=layer,
            fold=fold,
            derived_seed=ds,
            endpoint_rank=k,
        )

    return _BASIS_CACHE[key],k,True


base.get_basis=random_get_basis


def matched_projection(x,B):
    if not isinstance(B,RandomMatchedBasis):
        return ORIG_PROJECTION(x,B)

    target=ORIG_PROJECTION(
        x,
        B.ordered_basis,
    ).float()

    raw=ORIG_PROJECTION(
        x,
        B.random_basis,
    ).float()

    tn=float(target.norm())
    rn=float(raw.norm())

    zero_target=bool(tn<=EPS)
    degenerate=bool(tn>EPS and rn<=EPS)

    if zero_target:
        matched=torch.zeros_like(raw)
        scale=0.0

    elif degenerate:
        # Do not divide by a near-zero random projection.
        # Preserve the row for auditing; formal acceptance
        # will reject any such row.
        matched=torch.zeros_like(raw)
        scale=float("nan")

    else:
        scale=tn/rn
        matched=(raw*scale).float()

    mn=float(matched.norm())

    abs_err=abs(mn-tn)

    if tn>EPS:
        rel_err=abs_err/tn
    else:
        rel_err=0.0 if mn<=EPS else float("inf")

    _PATCH_AUDIT.append({
        "fold":B.fold,
        "derived_seed":B.derived_seed,
        "endpoint_rank":B.endpoint_rank,
        "target_ordered_norm":tn,
        "raw_random_norm":rn,
        "matched_random_norm":mn,
        "norm_scale":scale,
        "norm_abs_error":abs_err,
        "norm_rel_error":rel_err,
        "zero_target":zero_target,
        "degenerate_random":degenerate,
    })

    return matched


base.projection=matched_projection


def canonical_payload_path(z):
    return (
        CAN/"causal/full"/
        z["regime"]/
        z["quantizer"]/
        z["condition_id"]/
        f"layer_{int(z['layer'])}"/
        z["task"]/
        "causal.pt"
    )


def task2_save_torch(p,x):
    global _PATCH_AUDIT

    if (
        isinstance(x,dict)
        and x.get("format")=="plain_pca_complete_causal_v1"
        and x.get("method_names")==["rank32"]
    ):
        cp=canonical_payload_path(x)

        if not cp.is_file():
            raise RuntimeError(
                f"missing canonical Module11 payload {cp}"
            )

        c=torch.load(
            cp,
            map_location="cpu",
            weights_only=False,
        )

        if c["row_ids"]!=x["row_ids"]:
            raise RuntimeError(
                f"canonical row-id drift {cp}"
            )

        if not torch.equal(
            c["fp_pred"],
            x["fp_pred"],
        ):
            raise RuntimeError(
                f"canonical FP baseline drift {cp}"
            )

        if not torch.equal(
            c["q_pred"],
            x["q_pred"],
        ):
            raise RuntimeError(
                f"canonical Q baseline drift {cp}"
            )

        if not torch.equal(
            c["flip_row_indices"],
            x["flip_row_indices"],
        ):
            raise RuntimeError(
                f"canonical evaluation-mask/flip drift {cp}"
            )

        if "rank32" not in c["method_names"]:
            raise RuntimeError(
                f"canonical payload missing rank32 {cp}"
            )

        cj=c["method_names"].index("rank32")

        celig=c["method_eligible"][:,cj].bool()
        xelig=x["method_eligible"][:,0].bool()

        if not torch.equal(celig,xelig):
            raise RuntimeError(
                f"canonical rank32 eligibility drift {cp}"
            )

        n=len(x["row_ids"])

        eligible_idx=torch.nonzero(
            xelig,
            as_tuple=False,
        ).flatten().tolist()

        if len(_PATCH_AUDIT)!=len(eligible_idx):
            raise RuntimeError(
                "patch-audit length mismatch: "
                f"{len(_PATCH_AUDIT)} vs "
                f"{len(eligible_idx)}"
            )

        def fvec(fill=float("nan")):
            return torch.full(
                (n,),
                fill,
                dtype=torch.float64,
            )

        target=fvec()
        raw=fvec()
        matched=fvec()
        scale=fvec()
        abs_err=fvec()
        rel_err=fvec()
        derived_seed=torch.full(
            (n,),
            -1,
            dtype=torch.int64,
        )
        zero_target=torch.zeros(
            n,
            dtype=torch.bool,
        )
        degenerate=torch.zeros(
            n,
            dtype=torch.bool,
        )

        for ii,a in zip(eligible_idx,_PATCH_AUDIT):
            target[ii]=a["target_ordered_norm"]
            raw[ii]=a["raw_random_norm"]
            matched[ii]=a["matched_random_norm"]
            scale[ii]=a["norm_scale"]
            abs_err[ii]=a["norm_abs_error"]
            rel_err[ii]=a["norm_rel_error"]
            derived_seed[ii]=a["derived_seed"]
            zero_target[ii]=a["zero_target"]
            degenerate[ii]=a["degenerate_random"]

        # Canonical ordered-r32 norm must be the exact target
        # population/reference for this control.
        canon_norm=(
            c["patch_norm"][:,cj]
            .double()
        )

        finite=xelig & torch.isfinite(canon_norm)

        CANON_ATOL=1e-6
        CANON_RTOL=1e-6

        if finite.any():
            canon_abs=(
                target[finite]
                -canon_norm[finite]
            ).abs()

            canon_target_abs=(
                canon_norm[finite]
                .abs()
            )

            canon_rel=(
                canon_abs
                / canon_target_abs.clamp_min(1e-12)
            )

            canon_tol=(
                CANON_ATOL
                + CANON_RTOL*canon_target_abs
            )

            canon_bad=(
                canon_abs > canon_tol
            )

            norm_drift=float(
                canon_abs.max()
            )

            norm_drift_rel=float(
                canon_rel.max()
            )

            canon_violations=int(
                canon_bad.sum()
            )
        else:
            norm_drift=0.0
            norm_drift_rel=0.0
            canon_violations=0

        if canon_violations:
            raise RuntimeError(
                f"ordered-r32 target norm drift "
                f"violations={canon_violations} "
                f"max_abs={norm_drift} "
                f"max_rel={norm_drift_rel} "
                f"atol={CANON_ATOL} "
                f"rtol={CANON_RTOL} "
                f"at {cp}"
            )

        # Current canonical evaluation population.
        canon_eval=torch.zeros(
            n,
            dtype=torch.bool,
        )

        canon_eval[
            c["flip_row_indices"].long()
        ]=True

        eval_mask=canon_eval & xelig

        # Same-row causal success flags.
        fp=x["fp_pred"]
        q=x["q_pred"]
        qp=x["q_patched_pred"][:,0]
        fp_patched=x["fp_patched_pred"][:,0]

        forward=(qp==fp)
        reverse=(fp_patched==q)
        bidirectional=forward & reverse

        # Canonical ordered-r32 predictions and flags.
        oq=c["q_patched_pred"][:,cj]
        of=c["fp_patched_pred"][:,cj]

        ordered_forward=(oq==fp)
        ordered_reverse=(of==q)
        ordered_bidirectional=(
            ordered_forward
            & ordered_reverse
        )

        zero_eval=int(
            (zero_target & eval_mask).sum()
        )

        degen_eval=int(
            (degenerate & eval_mask).sum()
        )

        x.update({
            "format":
                "plain_pca_complete_matched_random_r32_v1",

            "scientific_method_names":[
                f"matched_random_r32_seed{BASE_SEED}"
            ],

            "random_control_rank":RANK,
            "random_seed":BASE_SEED,

            "random_subspace_policy":
                "fold-local rank32 random subspace "
                "inside current complete-PCA span",

            "norm_match_policy":
                "row-wise match to canonical ordered-r32 "
                "projection norm",

            "canonical_module11_payload":
                str(cp),

            "canonical_module11_payload_sha256":
                base.sha(cp),

            "canonical_rank32_method_index":
                int(cj),

            "canonical_evaluation_mask":
                canon_eval,

            "evaluation_mask":
                eval_mask,

            "target_ordered_norm":
                target.float(),

            "raw_random_norm":
                raw.float(),

            "matched_random_norm":
                matched.float(),

            "norm_scale":
                scale.float(),

            "norm_abs_error":
                abs_err.float(),

            "norm_rel_error":
                rel_err.float(),

            "derived_random_seed_by_row":
                derived_seed,

            "zero_target":
                zero_target,

            "degenerate_random":
                degenerate,

            "forward_success":
                forward,

            "reverse_success":
                reverse,

            "bidirectional_success":
                bidirectional,

            "ordered_rank32_q_patched_pred":
                oq,

            "ordered_rank32_fp_patched_pred":
                of,

            "ordered_rank32_forward_success":
                ordered_forward,

            "ordered_rank32_reverse_success":
                ordered_reverse,

            "ordered_rank32_bidirectional_success":
                ordered_bidirectional,

            "audit_counts":{
                "rows":int(n),
                "eligible":int(xelig.sum()),
                "evaluation_n":
                    int(eval_mask.sum()),
                "zero_target_all":
                    int(zero_target.sum()),
                "zero_target_eval":
                    zero_eval,
                "degenerate_all":
                    int(degenerate.sum()),
                "degenerate_eval":
                    degen_eval,
                "forward_success_eval":
                    int((forward&eval_mask).sum()),
                "reverse_success_eval":
                    int((reverse&eval_mask).sum()),
                "bidirectional_success_eval":
                    int(
                        (
                            bidirectional
                            & eval_mask
                        ).sum()
                    ),
                "ordered_forward_success_eval":
                    int(
                        (
                            ordered_forward
                            & eval_mask
                        ).sum()
                    ),
                "ordered_reverse_success_eval":
                    int(
                        (
                            ordered_reverse
                            & eval_mask
                        ).sum()
                    ),
                "ordered_bidirectional_success_eval":
                    int(
                        (
                            ordered_bidirectional
                            & eval_mask
                        ).sum()
                    ),
            },

            "canonical_target_norm_max_abs_drift":
                norm_drift,

            "canonical_target_norm_max_rel_drift":
                norm_drift_rel,

            "canonical_target_norm_atol":
                CANON_ATOL,

            "canonical_target_norm_rtol":
                CANON_RTOL,

            "canonical_target_norm_violations":
                canon_violations,
        })

        # Any nonzero-target / zero-random projection is
        # scientifically invalid and must never silently pass.
        if degen_eval:
            raise RuntimeError(
                f"degenerate random projections in "
                f"evaluation population: {degen_eval}"
            )

        # Zero target requires no-hook semantics. We reject
        # rather than silently treating a hooked zero patch as
        # an accepted formal row.
        if zero_eval:
            raise RuntimeError(
                f"zero ordered-r32 target rows present in "
                f"evaluation population: {zero_eval}; "
                "requires explicit no-hook handling"
            )

        # Row-wise norm-match audit.
        #
        # Use the standard scale-aware criterion
        #   abs_error <= atol + rtol * |target|
        # rather than imposing an absolute threshold on norms
        # whose magnitudes vary substantially across rows.
        MATCH_ATOL=1e-6
        MATCH_RTOL=1e-6

        good=(
            eval_mask
            & torch.isfinite(abs_err)
            & torch.isfinite(rel_err)
            & torch.isfinite(target)
        )

        if good.any():
            ae=abs_err[good].double()
            re=rel_err[good].double()
            tv=target[good].double().abs()

            allowed=(
                MATCH_ATOL
                + MATCH_RTOL*tv
            )

            violations=(
                ae > allowed
            )

            worst_abs=float(ae.max())
            median_abs=float(ae.median())
            p99_abs=float(
                torch.quantile(ae,0.99)
            )

            worst_rel=float(re.max())
            median_rel=float(re.median())
            p99_rel=float(
                torch.quantile(re,0.99)
            )

            n_violations=int(
                violations.sum()
            )
        else:
            worst_abs=0.0
            median_abs=0.0
            p99_abs=0.0
            worst_rel=0.0
            median_rel=0.0
            p99_rel=0.0
            n_violations=0

        x["norm_match_audit"]={
            "n_eval_rows":
                int(eval_mask.sum()),

            "n_finite_audit_rows":
                int(good.sum()),

            "max_abs_error_eval":
                worst_abs,

            "median_abs_error_eval":
                median_abs,

            "p99_abs_error_eval":
                p99_abs,

            "max_rel_error_eval":
                worst_rel,

            "median_rel_error_eval":
                median_rel,

            "p99_rel_error_eval":
                p99_rel,

            "atol":
                MATCH_ATOL,

            "rtol":
                MATCH_RTOL,

            "violations":
                n_violations,

            "zero_target_eval":
                zero_eval,

            "degenerate_random_eval":
                degen_eval,

            "pass":
                bool(
                    n_violations==0
                    and degen_eval==0
                    and zero_eval==0
                    and int(good.sum())
                        ==int(eval_mask.sum())
                ),
        }

        if not x["norm_match_audit"]["pass"]:
            raise RuntimeError(
                "row-wise norm-match audit failed: "
                f"{x['norm_match_audit']}"
            )

        print({
            "event":"task2_matched_random_payload",
            "regime":x["regime"],
            "condition_id":x["condition_id"],
            "task":x["task"],
            "seed":BASE_SEED,
            "evaluation_n":
                int(eval_mask.sum()),
            "forward":
                int((forward&eval_mask).sum()),
            "reverse":
                int((reverse&eval_mask).sum()),
            "bidirectional":
                int(
                    (
                        bidirectional
                        & eval_mask
                    ).sum()
                ),
            "worst_norm_abs_error":
                worst_abs,
            "worst_norm_rel_error":
                worst_rel,
        },flush=True)

        _PATCH_AUDIT=[]

    ORIG_SAVE_TORCH(p,x)



# ================================================================
# TASK-2 FIXED-CHOICE CANONICAL POPULATION LOCK — V2
#
# Scientific contract:
#   Task 2 uses EXACTLY the canonical Module-11 population.
#
# Canonical Module-11 payloads have two legitimate forms:
#
# A) No replay-filter fields:
#      canonical flip population == raw (FP != Q) population.
#      Treat all rows as replay-stable.
#
# B) Replay-filter fields present:
#      reproduce the stored q/fp mismatch sets exactly so that the
#      inherited V5 machinery reconstructs the identical stable mask.
#
# This shim controls ONLY the engineering replay-stability mask.
# Matched-random interventions remain genuine model forward passes.
# ================================================================

_CANON_FIXED_TASKS=[
    "arc_challenge",
    "squad2_answerability",
    "truthfulqa_mc",
    "hellaswag",
    "piqa",
]

_CANON_REPLAY_BY_N={}
_CANON_REPLAY_CALLS={}

if REGROW["regime"]=="fixed_choice":

    for _task in _CANON_FIXED_TASKS:

        _cp=(
            CAN/"causal/full"/"fixed_choice"/
            REGROW["quantizer"]/
            REGROW["condition_id"]/
            f"layer_{int(REGROW['layer'])}"/
            _task/"causal.pt"
        )

        if not _cp.is_file():
            raise RuntimeError(
                f"missing canonical fixed payload {_cp}"
            )

        _z=torch.load(
            _cp,
            map_location="cpu",
            weights_only=False,
        )

        for _key in [
            "row_ids",
            "q_pred",
            "fp_pred",
            "flip_row_indices",
        ]:
            if _key not in _z:
                raise RuntimeError(
                    f"canonical payload missing {_key}: {_cp}"
                )

        _n=len(_z["row_ids"])

        if _n in _CANON_REPLAY_BY_N:
            raise RuntimeError(
                f"fixed task row-count collision n={_n}"
            )

        _fp=_z["fp_pred"].cpu()
        _q=_z["q_pred"].cpu()

        _raw=torch.nonzero(
            _fp != _q,
            as_tuple=False,
        ).flatten().long()

        _canon=(
            _z["flip_row_indices"]
            .cpu()
            .long()
        )

        _has_stable=(
            "zero_replay_stable_mask" in _z
        )

        if _has_stable:

            for _key in [
                "zero_q_mismatch_indices",
                "zero_fp_mismatch_indices",
                "zero_replay_excluded_indices",
            ]:
                if _key not in _z:
                    raise RuntimeError(
                        f"canonical filtered payload missing "
                        f"{_key}: {_cp}"
                    )

            _stable=(
                _z["zero_replay_stable_mask"]
                .cpu()
                .bool()
            )

            _reconstructed=torch.nonzero(
                (_fp != _q) & _stable,
                as_tuple=False,
            ).flatten().long()

            if not torch.equal(
                _reconstructed,
                _canon,
            ):
                raise RuntimeError(
                    f"stored stable mask does not reconstruct "
                    f"canonical flips: {_cp}"
                )

            _qbad=(
                _z["zero_q_mismatch_indices"]
                .cpu()
                .long()
            )

            _fbad=(
                _z["zero_fp_mismatch_indices"]
                .cpu()
                .long()
            )

            _mode="stored_replay_filter"

        else:

            # Absence of replay-filter metadata is valid only when
            # Module 11's canonical population is exactly the raw
            # FP-vs-Q natural-flip population.
            if not torch.equal(
                _raw,
                _canon,
            ):
                raise RuntimeError(
                    f"canonical payload has no stable mask but "
                    f"raw flips != canonical flips: {_cp}"
                )

            _stable=torch.ones(
                _n,
                dtype=torch.bool,
            )

            _qbad=torch.empty(
                0,
                dtype=torch.long,
            )

            _fbad=torch.empty(
                0,
                dtype=torch.long,
            )

            _mode="implicit_all_stable"

        _CANON_REPLAY_BY_N[_n]={
            "task":_task,
            "payload":_z,
            "canonical_path":str(_cp),
            "mode":_mode,
            "stable_mask":_stable,
            "qbad":set(
                int(x)
                for x in _qbad.tolist()
            ),
            "fbad":set(
                int(x)
                for x in _fbad.tolist()
            ),
        }

        _CANON_REPLAY_CALLS[_task]=0

        print({
            "event":
                "task2_canonical_population_preflight",
            "task":_task,
            "rows":_n,
            "mode":_mode,
            "raw_flips":int(_raw.numel()),
            "canonical_flips":int(_canon.numel()),
            "excluded_rows":
                int((~_stable).sum()),
            "q_mismatch_rows":
                len(_CANON_REPLAY_BY_N[_n]["qbad"]),
            "fp_mismatch_rows":
                len(_CANON_REPLAY_BY_N[_n]["fbad"]),
        },flush=True)


    def canonical_fixed_zero_o1_aligned_replay(
        model,
        causal,
        token_lists,
        option_counts,
        label_ids,
        selected_indices,
        pad_id,
        source_batch_size,
    ):
        """
        Reconstruct the frozen Module-11 replay-stability decision.

        No scientific patch result is synthesized here. This is
        used only by the inherited zero/no-op replay diagnostic.
        """

        n=len(token_lists)

        if n not in _CANON_REPLAY_BY_N:
            raise RuntimeError(
                f"cannot identify fixed task from n={n}"
            )

        info=_CANON_REPLAY_BY_N[n]
        task=info["task"]
        z=info["payload"]

        call=_CANON_REPLAY_CALLS[task]

        if call==0:
            side="q"
            bad=info["qbad"]
        elif call==1:
            side="fp"
            bad=info["fbad"]
        else:
            raise RuntimeError(
                f"unexpected replay call count "
                f"task={task} call={call}"
            )

        _CANON_REPLAY_CALLS[task]=call+1

        idx=[
            int(x)
            for x in selected_indices
        ]

        pred=(
            z[f"{side}_pred"]
            .cpu()
            .numpy()
            .astype(np.int16)
        )

        ans=pred[idx].copy()

        pos={
            int(g):j
            for j,g in enumerate(idx)
        }

        for g in bad:

            if g not in pos:
                continue

            j=pos[g]

            k=int(option_counts[g])

            if k<2:
                raise RuntimeError(
                    f"cannot synthesize canonical zero-replay "
                    f"mismatch task={task} row={g} k={k}"
                )

            original=int(ans[j])

            candidate=(original+1)%k

            if candidate==original:
                raise RuntimeError(
                    "failed to construct mismatched prediction"
                )

            ans[j]=candidate

        return ans


    base.fixed_zero_o1_aligned_replay=(
        canonical_fixed_zero_o1_aligned_replay
    )


base.save_torch=task2_save_torch

# v5 argument parser only understands these two arguments.
sys.argv=[
    str(REF),
    "--array-id",str(ARRAY_ID),
    "--stage","full",
]

base.main()

if REGROW["regime"]=="fixed_choice":

    bad_calls={
        k:v
        for k,v in _CANON_REPLAY_CALLS.items()
        if v!=2
    }

    if bad_calls:
        raise RuntimeError(
            f"canonical replay call-count audit failed: "
            f"{bad_calls}"
        )

    print({
        "event":
            "task2_canonical_population_lock_pass",
        "condition_id":
            REGROW["condition_id"],
        "random_seed":
            BASE_SEED,
        "replay_calls":
            _CANON_REPLAY_CALLS,
    },flush=True)
