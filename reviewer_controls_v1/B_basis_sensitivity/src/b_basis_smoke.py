#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
RC = WS / "reviewer_controls_v1"

sys.path.insert(0, str(WS / "src"))

from cfv1_pipeline_common import (
    TASKS,
    projector_overlap,
)

FORMAL = WS / "outputs/phase1_mechanism_v1"
MODEL_TAG = "qwen25_7b_instruct"
CONDITION_ID = "gptq-w4a16-g128__qwen25_7b_instruct__calib-c4_v1"
LAYER = 27
FOLD = 0

OUT = (
    RC
    / "B_basis_sensitivity/results/summary/"
    / "b_basis_smoke.json"
)


def build_spectral_cache(target_id: str):
    collect = FORMAL / "collection" / target_id

    centered = {}
    scaled = []

    for task in TASKS:
        p = torch.load(
            collect / task / "hidden.pt",
            map_location="cpu",
            weights_only=False,
        )

        x = p["states"][LAYER].float()
        folds = torch.tensor(
            p["fold_ids"],
            dtype=torch.long,
        )

        x = x[folds != FOLD].contiguous()
        c = x - x.mean(0)

        centered[task] = c
        scaled.append(
            c / math.sqrt(float(c.shape[0]))
        )

    device = torch.device("cuda:0")

    pooled = torch.cat(
        scaled,
        dim=0,
    ).to(device=device, dtype=torch.float32)

    torch.manual_seed(4242 + LAYER * 100 + FOLD)
    torch.cuda.manual_seed_all(
        4242 + LAYER * 100 + FOLD
    )

    _, s, vh = torch.linalg.svd(
        pooled,
        full_matrices=False,
    )

    var = s.square()
    cumulative = torch.cumsum(var, 0) / var.sum()

    k99 = int(
        torch.searchsorted(
            cumulative,
            torch.tensor(
                0.99,
                device=device,
                dtype=cumulative.dtype,
            ),
        ).item()
    ) + 1

    B99 = vh[:k99].T.contiguous()

    task_vv = {}

    for task in TASKS:
        z = (
            centered[task]
            .to(device=device, dtype=torch.float32)
            @ B99
        )
        task_vv[task] = (
            z.var(0, unbiased=False)
            .detach()
            .cpu()
        )

    return {
        "B99": B99.detach().cpu(),
        "singular_values": s.detach().cpu(),
        "cumulative": cumulative.detach().cpu(),
        "task_vv": task_vv,
        "k99": k99,
    }


def materialize(cache, rho, tau_k, kmax):
    cumulative = cache["cumulative"]

    k = int(
        torch.searchsorted(
            cumulative,
            torch.tensor(
                rho,
                dtype=cumulative.dtype,
            ),
        ).item()
    ) + 1

    B = cache["B99"][:, :k].float()

    rels = []

    for task in TASKS:
        vv = cache["task_vv"][task][:k].float()
        rels.append(
            vv / vv.sum().clamp_min(1e-12)
        )

    rel = torch.stack(rels, dim=0)

    tau = float(tau_k / k)

    support = (
        (rel >= tau).sum(0) >= 5
    )

    idx = torch.nonzero(
        support,
        as_tuple=False,
    ).flatten()

    precap = int(idx.numel())
    cap_hit = False

    if kmax is not None and idx.numel() > kmax:
        cap_hit = True

        score = rel[:, idx].amin(0)

        idx = idx[
            torch.argsort(
                score,
                descending=True,
            )[:kmax]
        ]

        idx = idx.sort().values

    basis = B[:, idx].contiguous()

    return {
        "basis": basis,
        "candidate_pca_k": k,
        "precap_shared_k": precap,
        "actual_shared_rank": int(basis.shape[1]),
        "cap_hit": cap_hit,
        "tau": tau,
    }


def check_target(target_id: str):
    cache = build_spectral_cache(target_id)

    configs = []

    kmax_values = [48, 96, 128, None]
    rhos = [0.90, 0.95, 0.99]
    tauks = [0.05, 0.10, 0.20]

    for kmax in kmax_values:
        for rho in rhos:
            for tauk in tauks:
                fit = materialize(
                    cache,
                    rho=rho,
                    tau_k=tauk,
                    kmax=kmax,
                )

                name = (
                    f"kmax-{'uncapped' if kmax is None else f'{kmax:03d}'}"
                    f"__rho-{int(round(rho*100)):03d}"
                    f"__tauk-{int(round(tauk*100)):03d}"
                )

                configs.append({
                    "config_id": name,
                    "max_shared_dim":
                        "uncapped" if kmax is None else kmax,
                    "rho": rho,
                    "tau_k": tauk,
                    "candidate_pca_k":
                        fit["candidate_pca_k"],
                    "precap_shared_k":
                        fit["precap_shared_k"],
                    "actual_shared_rank":
                        fit["actual_shared_rank"],
                    "cap_hit":
                        fit["cap_hit"],
                })

    baseline = materialize(
        cache,
        rho=0.95,
        tau_k=0.10,
        kmax=48,
    )

    old = torch.load(
        FORMAL / "basis" / target_id / "bases.pt",
        map_location="cpu",
        weights_only=False,
    )

    oldB = (
        old["layers"][str(LAYER)][str(FOLD)]["basis"]
        .float()
    )

    newB = baseline["basis"].float()

    if oldB.shape != newB.shape:
        raise RuntimeError(
            f"frozen baseline rank mismatch: "
            f"old={oldB.shape} new={newB.shape}"
        )

    overlap = projector_overlap(
        oldB,
        newB,
    )

    if overlap < 0.999:
        raise RuntimeError(
            f"baseline basis reproduction failed: overlap={overlap}"
        )

    return {
        "target_id": target_id,
        "k99": cache["k99"],
        "baseline_old_new_overlap": overlap,
        "baseline_shared_rank":
            int(newB.shape[1]),
        "configs": configs,
    }


def main():
    fp = check_target(
        f"fp__{MODEL_TAG}"
    )

    q = check_target(
        f"q__{CONDITION_ID}"
    )

    for obj in (fp, q):
        if len(obj["configs"]) != 36:
            raise RuntimeError("Cartesian grid != 36")

    OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "status": "PASS",
        "artifact_type": "B_basis_sensitivity_smoke",
        "scientific_status": "SMOKE_NOT_FORMAL",
        "model_tag": MODEL_TAG,
        "condition_id": CONDITION_ID,
        "layer": LAYER,
        "fold": FOLD,
        "cartesian_configs": 36,
        "fp": fp,
        "q": q,
    }

    OUT.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("B_BASIS_SMOKE_PASS=true")
    print(
        "FP baseline overlap=",
        fp["baseline_old_new_overlap"],
    )
    print(
        "Q baseline overlap=",
        q["baseline_old_new_overlap"],
    )
    print(f"output={OUT}")


if __name__ == "__main__":
    main()
