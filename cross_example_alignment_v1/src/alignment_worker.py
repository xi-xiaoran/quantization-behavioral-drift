#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json
import os
import time

import torch


ROOT=Path("/path/to/root")
WS=ROOT/"workspace"

OUT=WS/"cross_example_alignment_v1"
P2=WS/"p2_candidate_interface_v1"
RC=WS/"reviewer_controls_v1"

PROTOCOL=OUT/"protocol/CROSS_EXAMPLE_ALIGNMENT_PROTOCOL_v1.json"

EXPECTED_PROTOCOL_SHA=(
    "4da4ee93c2fff647bfedccfa0cdf6bcf"
    "609f03cbe283b904cab1bd926e97dc67"
)


def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with open(tmp,"w") as f:
        json.dump(obj,f,indent=2)
    os.replace(tmp,path)


def load_pt(path: Path):
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
    except Exception:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )


def row_indices(all_ids, selected_ids):
    pos={rid:i for i,rid in enumerate(all_ids)}
    try:
        idx=[pos[rid] for rid in selected_ids]
    except KeyError as e:
        raise RuntimeError(f"selected row missing: {e}")
    if len(set(idx))!=len(idx):
        raise RuntimeError("duplicate selected row")
    return torch.tensor(idx,dtype=torch.long)


def normalize_rows(x: torch.Tensor, label: str):
    x=x.float().contiguous()

    if not torch.isfinite(x).all():
        raise RuntimeError(f"{label}: nonfinite axis")

    norms=x.norm(dim=1)

    if not torch.isfinite(norms).all():
        raise RuntimeError(f"{label}: nonfinite norm")

    zero=(norms<=0)
    if bool(zero.any()):
        raise RuntimeError(
            f"{label}: selected population contains "
            f"{int(zero.sum())} zero-norm rows"
        )

    x=x/norms[:,None]

    err=(x.norm(dim=1)-1).abs().max().item()

    if err>2e-5:
        raise RuntimeError(
            f"{label}: unit norm error {err}"
        )

    return x, {
        "rows":int(x.shape[0]),
        "hidden_dim":int(x.shape[1]),
        "pre_normalization_norm_min":float(norms.min()),
        "pre_normalization_norm_median":float(norms.median()),
        "pre_normalization_norm_max":float(norms.max()),
        "post_normalization_max_abs_norm_error":float(err),
    }


def spectral_metrics(
    task_axes: dict[str,torch.Tensor],
    label: str,
):
    if len(task_axes)!=2:
        raise RuntimeError(
            f"{label}: expected exactly two tasks"
        )

    shapes={k:tuple(v.shape) for k,v in task_axes.items()}

    ns={v.shape[0] for v in task_axes.values()}
    ds={v.shape[1] for v in task_axes.values()}

    if len(ns)!=1:
        raise RuntimeError(
            f"{label}: task row counts unequal {shapes}"
        )

    if len(ds)!=1:
        raise RuntimeError(
            f"{label}: hidden dims unequal {shapes}"
        )

    # Equal row count per task => concatenation is exactly equal-task weighting.
    U=torch.cat(
        [task_axes[k] for k in sorted(task_axes)],
        dim=0,
    ).contiguous()

    N,d=U.shape

    # Validate the unit-axis matrix independently of the CUDA SVD.
    # Multiplication remains float32, but accumulation is float64.
    row_norm_sq=torch.sum(
        U*U,
        dim=1,
        dtype=torch.float64,
    )

    direct_energy=float(row_norm_sq.sum())
    direct_trace_error=abs(
        direct_energy-float(N)
    )
    direct_trace_rel_error=(
        direct_trace_error/float(N)
    )

    # normalize_rows() already enforces rowwise unit norm.
    # This is an independent aggregate consistency gate.
    if direct_trace_rel_error > 1e-4:
        raise RuntimeError(
            f"{label}: unit-axis direct trace mismatch "
            f"energy={direct_energy} N={N} "
            f"rel={direct_trace_rel_error}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA required for formal exact SVD worker"
        )

    device=torch.device("cuda:0")

    free,total=torch.cuda.mem_get_info()

    print(json.dumps({
        "event":"svd_start",
        "label":label,
        "shape":[N,d],
        "gpu":torch.cuda.get_device_name(0),
        "free_GB":free/1024**3,
        "total_GB":total/1024**3,
    }),flush=True)

    t0=time.time()

    Ug=U.to(device=device,dtype=torch.float32)

    # Exact singular spectrum of the unit-axis matrix.
    s=torch.linalg.svdvals(Ug)

    torch.cuda.synchronize()

    elapsed=time.time()-t0

    s=s.detach().cpu().double()

    if not torch.isfinite(s).all():
        raise RuntimeError(
            f"{label}: nonfinite singular values"
        )

    energy=s.square()

    total_energy=float(energy.sum())

    # CUDA float32 SVD is not expected to preserve the Frobenius
    # trace to near machine precision on matrices of this size.
    # Compare against the independently computed unit-axis energy.
    svd_trace_error=abs(
        total_energy-direct_energy
    )
    svd_trace_rel_error=(
        svd_trace_error/direct_energy
    )

    # 0.1% is a numerical implementation gate, not a scientific
    # acceptance criterion. The failed first smoke was ~0.026%.
    if svd_trace_rel_error > 1e-3:
        raise RuntimeError(
            f"{label}: CUDA SVD trace mismatch "
            f"sum_s2={total_energy} "
            f"direct={direct_energy} "
            f"rel={svd_trace_rel_error}"
        )

    # All reported spectrum quantities are trace fractions.
    # Normalize the numerical spectrum exactly to unit trace.
    eig=energy/energy.sum()

    cumulative=torch.cumsum(eig,dim=0)

    def r_at(frac):
        return int(
            torch.searchsorted(
                cumulative,
                torch.tensor(
                    frac,
                    dtype=cumulative.dtype,
                ),
                right=False,
            ).item()
        )+1

    def top_energy(r):
        rr=min(int(r),len(eig))
        return float(eig[:rr].sum())

    sum_lambda_sq=float(eig.square().sum())

    participation_ratio=1.0/sum_lambda_sq

    # For M=(1/N)U^T U with unit rows:
    #
    # tr(M^2) = 1/N + ((N-1)/N) * A2
    #
    # where A2 is mean_{i != j}(u_i^T u_j)^2.
    # Using the trace-normalized spectrum avoids propagating
    # the tiny CUDA SVD trace error into A2.
    pair_sq=(
        float(N)*sum_lambda_sq-1.0
    )/float(N-1)

    if pair_sq < -1e-12:
        raise RuntimeError(
            f"{label}: negative pairwise squared alignment "
            f"{pair_sq}"
        )

    pair_sq=max(0.0,pair_sq)

    out={
        "label":label,
        "N":int(N),
        "hidden_dim":int(d),

        "participation_ratio":
            float(participation_ratio),

        "participation_ratio_fraction":
            float(participation_ratio/d),

        "r50":r_at(0.50),
        "r80":r_at(0.80),
        "r90":r_at(0.90),
        "r95":r_at(0.95),

        "r50_fraction":r_at(0.50)/d,
        "r80_fraction":r_at(0.80)/d,
        "r90_fraction":r_at(0.90)/d,
        "r95_fraction":r_at(0.95)/d,

        "top1_energy":top_energy(1),
        "top4_energy":top_energy(4),
        "top16_energy":top_energy(16),
        "top32_energy":top_energy(32),
        "top64_energy":top_energy(64),
        "top128_energy":top_energy(128),

        "mean_pairwise_squared_alignment":
            float(pair_sq),

        "chance_isotropic_squared_alignment":
            float(1.0/d),

        "chance_normalized_squared_alignment_d_times_A2":
            float(d*pair_sq),

        "spectral_trace":
            float(eig.sum()),

        "direct_unit_axis_energy":
            float(direct_energy),

        "direct_trace_error_vs_N":
            float(direct_trace_error),

        "direct_trace_relative_error":
            float(direct_trace_rel_error),

        "raw_sum_singular_value_squared":
            float(total_energy),

        "svd_trace_error_vs_direct":
            float(svd_trace_error),

        "svd_trace_relative_error_vs_direct":
            float(svd_trace_rel_error),

        "svd_seconds":
            float(elapsed),

        "spectrum_rank":
            int(len(eig)),

        # Save eigenvalue spectrum separately in result payload.
        "eigenvalues":
            eig.float(),

        "task_shapes":
            {k:list(v) for k,v in shapes.items()},
    }

    print(json.dumps({
        "event":"svd_done",
        "label":label,
        "N":N,
        "d":d,
        "PR":participation_ratio,
        "r90":out["r90"],
        "E16":out["top16_energy"],
        "dA2":out[
            "chance_normalized_squared_alignment_d_times_A2"
        ],
        "seconds":elapsed,
    }),flush=True)

    del Ug
    torch.cuda.empty_cache()

    return out


def fixed_axes(
    protocol,
    model_tag,
    population,
):
    if population=="primary":
        key="primary_selected_row_ids"
    elif population=="matched800":
        key="matched800_selected_row_ids"
    else:
        raise ValueError(population)

    axes={}
    meta={}

    for task in ["piqa","squad2_answerability"]:

        p=(
            RC/
            "A_readout_geometry/intermediate/jacobian_cache"/
            model_tag/task/"jacobian.pt"
        )

        obj=load_pt(p)

        final=max(int(x) for x in obj["layers"])

        selected=protocol[
            "fixed_choice_selection"
        ][task][key]

        idx=row_indices(
            obj["row_ids"],
            selected,
        )

        option=torch.tensor(
            [int(x) for x in obj["option_counts"]],
            dtype=torch.long,
        )

        ranks=obj["local_ranks"][final].to(
            torch.long
        )

        if not torch.all(option[idx]==2):
            raise RuntimeError(
                f"{model_tag} {task}: non-K2 selected row"
            )

        if not torch.all(ranks[idx]==1):
            raise RuntimeError(
                f"{model_tag} {task}: non-rank1 selected row"
            )

        # Stored basis shape [N, max_rank, d].
        raw=obj["basis"][final][idx,0,:]

        u,nmeta=normalize_rows(
            raw,
            f"fixed|{model_tag}|{task}|{population}",
        )

        axes[task]=u
        meta[task]={
            **nmeta,
            "artifact_path":str(p),
            "artifact_sha256":sha256_file(p),
            "final_layer":int(final),
        }

    return axes,meta


def p2_axes(
    protocol,
    manifest_path,
    population,
):
    m=json.load(open(manifest_path))

    if population=="primary":
        key="primary_selected_row_ids"
    elif population=="stable":
        key="stable_selected_row_ids"
    else:
        raise ValueError(population)

    axes={}
    meta={}

    for task in ["lambada","triviaqa"]:

        sp=Path(m["tasks"][task]["scores_path"])

        obj=load_pt(sp)

        selected=protocol[
            "p2_selection"
        ][task][key]

        idx=row_indices(
            obj["row_ids"],
            selected,
        )

        raw=obj["scores"]["2"][idx]

        u,nmeta=normalize_rows(
            raw,
            f"p2|{m['condition_id']}|{task}|{population}",
        )

        axes[task]=u

        mask_path=(
            P2/"candidates/formal/condition_masks"/
            m["quantizer"]/
            m["condition_id"]/
            f"{task}.pt"
        )

        cm=load_pt(mask_path)

        if cm["row_ids"]!=obj["row_ids"]:
            raise RuntimeError(
                f"{m['condition_id']} {task}: mask row mismatch"
            )

        if population=="stable":
            stable=~cm[
                "natural_flip_mask"
            ].bool()

            if not torch.all(stable[idx]):
                raise RuntimeError(
                    f"{m['condition_id']} {task}: "
                    "stable population contains flip row"
                )

        meta[task]={
            **nmeta,
            "score_path":str(sp),
            "score_sha256":sha256_file(sp),
            "candidate_mask_path":str(mask_path),
            "candidate_mask_sha256":
                sha256_file(mask_path),
        }

    return axes,meta,m


def tensor_free_metric_dict(x):
    return {
        k:v
        for k,v in x.items()
        if k!="eigenvalues"
    }


def main():
    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--kind",
        required=True,
        choices=["fixed","p2"],
    )

    ap.add_argument(
        "--model-tag",
        default=None,
    )

    ap.add_argument(
        "--p2-manifest",
        default=None,
    )

    ap.add_argument(
        "--output",
        required=True,
    )

    args=ap.parse_args()

    actual_sha=sha256_file(PROTOCOL)

    if actual_sha!=EXPECTED_PROTOCOL_SHA:
        raise RuntimeError(
            "protocol SHA drift: "
            f"{actual_sha} != {EXPECTED_PROTOCOL_SHA}"
        )

    protocol=json.load(open(PROTOCOL))

    outpath=Path(args.output)

    if args.kind=="fixed":

        if args.model_tag is None:
            raise RuntimeError(
                "--model-tag required for fixed"
            )

        result={
            "status":"PASS",
            "format":
                "cross_example_alignment_fixed_v1",
            "protocol_sha256":actual_sha,
            "worker_sha256":sha256_file(
                Path(__file__).resolve()
            ),
            "kind":"fixed",
            "model_tag":args.model_tag,
            "gpu":torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None,
            "populations":{},
        }

        for pop in ["primary","matched800"]:

            axes,meta=fixed_axes(
                protocol,
                args.model_tag,
                pop,
            )

            metric=spectral_metrics(
                axes,
                f"fixed|{args.model_tag}|{pop}",
            )

            eig=metric.pop("eigenvalues")

            result["populations"][pop]={
                "metrics":metric,
                "task_meta":meta,
                "eigenvalues":eig,
            }

    else:

        if args.p2_manifest is None:
            raise RuntimeError(
                "--p2-manifest required for p2"
            )

        mp=Path(args.p2_manifest)

        m=json.load(open(mp))

        result={
            "status":"PASS",
            "format":
                "cross_example_alignment_p2_v1",
            "protocol_sha256":actual_sha,
            "worker_sha256":sha256_file(
                Path(__file__).resolve()
            ),
            "kind":"p2",
            "model_tag":m["model_tag"],
            "quantizer":m["quantizer"],
            "condition_id":m["condition_id"],
            "p2_cell_index":int(m["p2_cell_index"]),
            "p2_manifest_path":str(mp),
            "p2_manifest_sha256":sha256_file(mp),
            "gpu":torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None,
            "populations":{},
        }

        for pop in ["primary","stable"]:

            axes,meta,m2=p2_axes(
                protocol,
                mp,
                pop,
            )

            metric=spectral_metrics(
                axes,
                f"p2|{m2['condition_id']}|{pop}",
            )

            eig=metric.pop("eigenvalues")

            result["populations"][pop]={
                "metrics":metric,
                "task_meta":meta,
                "eigenvalues":eig,
            }

    # torch.save because spectrum is a Tensor.
    outpath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp=outpath.with_suffix(
        outpath.suffix+".tmp"
    )

    torch.save(result,tmp)
    os.replace(tmp,outpath)

    print(
        "CROSS_EXAMPLE_ALIGNMENT_WORKER_PASS=true",
        args.kind,
        str(outpath),
        flush=True,
    )


if __name__=="__main__":
    main()
