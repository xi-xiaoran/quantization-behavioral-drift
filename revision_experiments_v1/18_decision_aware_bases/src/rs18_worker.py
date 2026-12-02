#!/usr/bin/env python3
"""Module 18: decision-aware shared bases, decision-axis geometry, independent label pools.

For every final-site cell of Module 17 (5 models x 4 perturbations x 9 conditions) this worker
re-collects the paired states with the Module-17 code path and then evaluates, on changed decisions:
  pca_rank16 / pca_endpoint   the Module-17 shared PCA basis (reference; reproduces Module 17)
  g_r{R}, g_full              gradient basis: SVD of unit logit-difference gradients of the
                              training-fold changed rows (output side only)
  d_r{R}, d_full              difference basis: SVD of the state differences of the training-fold
                              changed rows
Bases are cross-fitted: a row in fold f is patched with a basis fitted on changed rows of the other folds.
It also records the spectrum of the decision axes of changed rows (no basis involved).
POOLB cells repeat Pool-20 and Pool-200 with an independently ordered word pool (PCA basis only).

All model, prompt, row, hook and replay code is imported from the Module-17 worker unchanged.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("RR_ROOT", "/path/to/root"))
WS = ROOT / "workspace"
REV = WS / "revision_experiments_v1"
MOD17 = REV / "17_readout_sharing_grid"
MOD = REV / "18_decision_aware_bases"
REGISTRY_TSV = MOD / "protocol/RS18_CELL_REGISTRY_v1.tsv"
sys.path.insert(0, str(MOD17 / "src"))
import rs17_worker as w  # noqa: E402

FWD_RANKS = [2, 4, 8, 16, 32, 64, 128, 256]
REV_RANKS = [4, 16, 64, 256]
POOLB_RANKS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
SPECTRUM_KEEP = 512
log = w.log


def job_cells(job: int) -> list[dict]:
    with open(REGISTRY_TSV) as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if int(r["job"]) == job]
    if not rows:
        raise RuntimeError(f"no cells for job={job}")
    for r in rows:
        r["cell"], r["job"], r["layer"] = int(r["cell"]), int(r["job"]), int(r["layer"])
    if len({(r["model_tag"], r["perturbation"], r["condition_id"]) for r in rows}) != 1:
        raise RuntimeError(f"job {job} mixes models/perturbations")
    return rows


def cell_out(cell, stage):
    return (MOD / ("smoke" if stage != "full" else "full") / cell["experiment"] / cell["arm"]
            / cell["perturbation"] / cell["model_tag"] / f"layer_{cell['layer']}")


# ----------------------------------------------------------------------------- rows
_WORD_POOL_17 = w.word_pool


def word_pool_b(tok):
    """Same single-token nouns as Module 17, in an independent seeded order."""
    pool = _WORD_POOL_17(tok)
    return sorted(pool, key=lambda x: w.stable_hash(f"poolorderB|{x[0]}"))


def build_rows(cell, tok, model_entry, smoke, pipe):
    exp, arm, model_tag = cell["experiment"], cell["arm"], cell["model_tag"]
    if exp == "E2":
        return w.build_e2_rows(tok, model_entry, model_tag, arm, smoke, "v2", pipe)
    if exp == "E1":
        return w.build_e1_rows(tok, arm, smoke, "v2")
    if exp == "O":
        return w.build_o_rows(tok, model_tag, smoke, "v2")
    if exp == "POOLB":
        size = {"pool20b": 20, "pool200b": 200}[arm]
        orig_pool, orig_sizes = w.word_pool, dict(w.POOL_SIZES)
        try:
            w.word_pool = word_pool_b
            w.POOL_SIZES[arm] = size
            rs = w.build_e2_rows(tok, model_entry, model_tag, arm, smoke, "v2", pipe)
        finally:
            w.word_pool = orig_pool
            w.POOL_SIZES.clear()
            w.POOL_SIZES.update(orig_sizes)
        a = [x for x, _ in _WORD_POOL_17(tok)[:size]]
        b = [x for x, _ in word_pool_b(tok)[:size]]
        rs["stats"]["pool_b_words_head"] = b[:8]
        rs["stats"]["overlap_with_original_pool"] = len(set(a) & set(b)) / size
        return rs
    raise RuntimeError(exp)


# ----------------------------------------------------------------------------- bases
def unit_rows(x: torch.Tensor) -> torch.Tensor:
    n = x.norm(dim=1, keepdim=True)
    return x / n.clamp_min(1e-12)


def svd_basis(stack: torch.Tensor, device):
    """Right singular vectors of an [n, d] stack (uncentered), ordered by singular value."""
    x = stack.float().to(device)
    _u, s, vh = torch.linalg.svd(x, full_matrices=False)
    keep = int((s > s[0] * 1e-6).sum()) if s.numel() else 0
    out = {"basis": vh[:keep].T.contiguous().float().cpu(), "sv": s[:SPECTRUM_KEEP].float().cpu(), "rank": keep}
    del x, _u, s, vh
    torch.cuda.empty_cache()
    return out


def fit_decision_bases(grads, deltas, folds, device):
    """grads: list of [K_i-1, d] tensors (one per changed row), deltas: [n, d]. Cross-fitted by fold."""
    folds = np.asarray(folds)
    out = {}
    for f in range(5):
        tr = np.nonzero(folds != f)[0]
        g_rows = [unit_rows(grads[i].float()) for i in tr if grads[i] is not None and grads[i].shape[0] > 0]
        if len(tr) == 0 or not g_rows:
            out[f] = None
            continue
        out[f] = {"g": svd_basis(torch.cat(g_rows, 0), device), "d": svd_basis(deltas[tr], device),
                  "n_train_rows": int(len(tr)), "n_grad_rows": int(sum(x.shape[0] for x in g_rows))}
    return out


def axis_spectrum(axes: torch.Tensor, device) -> dict:
    """Second-moment spectrum of unit decision axes [n, d]."""
    a = unit_rows(axes.float()).to(device)
    s = torch.linalg.svdvals(a)
    lam = s.square()
    lam = lam / lam.sum()
    cum = torch.cumsum(lam, 0)
    r90 = int(torch.searchsorted(cum, torch.tensor(0.9, device=cum.device)).item()) + 1
    n = a.shape[0]
    g = a @ a.T
    mean_sq = float((g.square().sum() - n) / max(1, n * (n - 1)))
    out = {"n": int(n), "participation_ratio": float(1.0 / lam.square().sum()), "top1": float(lam[0]),
           "top16": float(lam[:16].sum()), "r90": r90, "mean_pairwise_sq_cos": mean_sq,
           "eig_head": [float(x) for x in lam[:64].cpu()]}
    del a, s, g
    torch.cuda.empty_cache()
    return out


def patches_for(method, deltas, folds, pca, dab):
    """Projection patches for changed rows. Returns [n, d] patches and an eligibility mask."""
    n, d = deltas.shape
    P = torch.zeros((n, d), dtype=torch.float32)
    el = torch.zeros(n, dtype=torch.bool)
    for i in range(n):
        f = folds[i]
        x = deltas[i].float()
        if method.startswith("pca_"):
            B = pca[f]["basis"]
            if method == "pca_endpoint":
                Bm = B
            else:
                r = int(method.replace("pca_rank", ""))
                if B.shape[1] < r:
                    continue
                Bm = B[:, :r]
        else:
            kind, tag = method.split("_", 1)
            if dab[f] is None:
                continue
            B = dab[f][kind]["basis"]
            if tag == "full":
                Bm = B
            else:
                r = int(tag[1:])
                if B.shape[1] < r:
                    continue
                Bm = B[:, :r]
        P[i] = Bm @ (Bm.T @ x)
        el[i] = True
    return P, el


def q_axis(grads_row, cand_row, other_token):
    """Gradient of z[other] - z[c0] for one row given gradients of z[c_j] - z[c_0], j >= 1."""
    j = cand_row.index(int(other_token))
    return grads_row[j - 1]


# ----------------------------------------------------------------------------- cell
def run_cell(cell, rs, stage, fp_model, q_model, pipe, tok, qckpt, noise_info, out):
    rows, exp, layer = rs["rows"], cell["experiment"], cell["layer"]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    fp_layer = pipe.get_transformer_layers(fp_model)[layer]
    q_layer = pipe.get_transformer_layers(q_model)[layer]
    fc = w.collect(fp_model, fp_layer, rs, pad_id, "fp")
    qc = w.collect(q_model, q_layer, rs, pad_id, "q")
    d = int(fc["states"].shape[1])
    fp_pred, q_pred = fc["pred"], qc["pred"]
    flips = torch.nonzero(fp_pred != q_pred, as_tuple=False).flatten().tolist()
    nf = len(flips)
    log("collected", cell=cell["cell"], rows=len(rows), flips=nf, flip_rate=nf / len(rows))
    gates = {"zero_patch_q": w.gate_zero_patch(q_model, q_layer, rs, q_pred, pad_id, flips, "Q", d),
             "zero_patch_fp": w.gate_zero_patch(fp_model, fp_layer, rs, fp_pred, pad_id, flips, "FP", d)}
    dev = torch.device("cuda:0")
    pca = w.fit_bases(fc["states"], rows, dev)
    folds = [rows[i]["fold"] for i in flips]
    deltas = fc["states"][flips].float() - qc["states"][flips].float()
    base = {**cell, "stage": stage, "rows": len(rows), "flips": nf, "flip_rate": nf / len(rows),
            "rows_stats": rs["stats"], "quantized_checkpoint": qckpt, "noise_info": noise_info}

    grad_info, geometry, dab_q, dab_f = {}, {}, None, None
    if exp == "POOLB":
        fwd_methods = [f"pca_rank{r}" for r in POOLB_RANKS] + ["pca_endpoint"]
        rev_methods = ["pca_rank16", "pca_endpoint"]
    else:
        cand_q, cand_f = w.flip_candidates(rs, flips, fp_pred, q_pred)
        grads = {}
        for side, mdl, lay, cl, sgn in (("q", q_model, q_layer, cand_q, 1.0), ("fp", fp_model, fp_layer, cand_f, -1.0)):
            src, ratio = "own_model", None
            try:
                g = w.readout_grads_subset(mdl, lay, rs, flips, cl, pad_id)
                ok, ratio = w.gradient_is_faithful(mdl, lay, rs, flips, cl, g, sgn * deltas, pad_id)
                if not ok:
                    raise RuntimeError(f"finite-difference check failed: {ratio}")
            except Exception as e:
                log("readout_grad_fallback", cell=cell["cell"], side=side, error=f"{type(e).__name__}: {str(e)[:300]}")
                g = w.readout_grads_subset(fp_model, fp_layer, rs, flips, cl, pad_id)
                src = "fp_model"
            grads[side] = g
            grad_info[side] = {"source": src, "fd_ratio": ratio}
        log("readout_grads", cell=cell["cell"], **grad_info)
        dab_q = fit_decision_bases(grads["q"], deltas, folds, dev)       # forward: patch the perturbed model
        dab_f = fit_decision_bases(grads["fp"], deltas, folds, dev)      # reverse: patch the full-precision model
        # decision axes of changed rows on the full-precision model: d(z[q_pred] - z[fp_pred]) / dh at the FP state
        def q_token(i):
            return rows[i]["cand_ids"][int(q_pred[i])] if rs["decision"] == "candidates" else int(q_pred[i])
        ax = torch.stack([q_axis(grads["fp"][k], cand_f[k], q_token(i)) for k, i in enumerate(flips)])
        geometry["fp_axes_all"] = axis_spectrum(ax, dev)
        tasks = np.array([rows[i]["task"] for i in flips])
        for t in sorted(set(tasks.tolist())):
            sel = np.nonzero(tasks == t)[0]
            if len(sel) >= 50:
                geometry[f"fp_axes_{t}"] = axis_spectrum(ax[sel], dev)
        # all local readout directions (every K-1 gradient of every changed row), the span the gradient basis targets
        geometry["fp_readout_rows_all"] = axis_spectrum(torch.cat([g for g in grads["fp"] if g.shape[0] > 0], 0), dev)
        geometry["delta_all"] = axis_spectrum(deltas, dev)
        log("geometry", cell=cell["cell"], **{k: {kk: vv for kk, vv in v.items() if kk != "eig_head"} for k, v in geometry.items()})
        fwd_methods = (["pca_rank16", "pca_endpoint"] + [f"g_r{r}" for r in FWD_RANKS] + ["g_full"]
                       + [f"d_r{r}" for r in FWD_RANKS] + ["d_full"])
        rev_methods = (["pca_rank16", "pca_endpoint"] + [f"g_r{r}" for r in REV_RANKS] + ["g_full"]
                       + [f"d_r{r}" for r in REV_RANKS] + ["d_full"])
        if stage != "full":
            fwd_methods = ["pca_rank16", "pca_endpoint", "g_r4", "g_r16", "g_full", "d_r4", "d_r16", "d_full"]
            rev_methods = ["pca_rank16", "pca_endpoint", "g_r16", "d_r16"]

    methods = list(fwd_methods)
    M = len(methods)
    qout = torch.full((nf, M), -1, dtype=torch.int64)
    fout = torch.full((nf, M), -1, dtype=torch.int64)
    elig_f = torch.zeros((nf, M), dtype=torch.bool)
    elig_r = torch.zeros((nf, M), dtype=torch.bool)
    pnorm = torch.full((nf, M), float("nan"))
    for j, meth in enumerate(methods):
        Pq, el = patches_for(meth, deltas, folds, pca, dab_q)
        elig_f[:, j], pnorm[:, j] = el, Pq.norm(dim=1)
        if nf:
            qout[:, j] = w.replay_subset(q_model, q_layer, rs, flips, Pq, pad_id)
        msg = {"forward": float(((qout[:, j] == fp_pred[flips]) & el).sum() / max(1, int(el.sum())))}
        if meth in rev_methods:
            Pf, el_r = patches_for(meth, -deltas, folds, pca, dab_f)
            elig_r[:, j] = el_r
            if nf:
                fout[:, j] = w.replay_subset(fp_model, fp_layer, rs, flips, Pf, pad_id)
            msg["reverse"] = float(((fout[:, j] == q_pred[flips]) & el_r).sum() / max(1, int(el_r.sum())))
        log("method_done", cell=cell["cell"], method=meth, eligible=int(el.sum()), **msg)

    def spectra(dab):
        if dab is None:
            return None
        return {f: None if v is None else {"g_rank": v["g"]["rank"], "d_rank": v["d"]["rank"],
                                           "n_train_rows": v["n_train_rows"], "n_grad_rows": v["n_grad_rows"],
                                           "g_sv": v["g"]["sv"], "d_sv": v["d"]["sv"]} for f, v in dab.items()}
    payload = {
        "format": "rs18_causal_v1", **base,
        "row_ids": [r["row_id"] for r in rows], "tasks": [r["task"] for r in rows], "folds": [r["fold"] for r in rows],
        "fp_pred": fp_pred, "q_pred": q_pred, "fp_margin": fc["margin"], "q_margin": qc["margin"],
        "flip_row_indices": torch.tensor(flips, dtype=torch.int64),
        "method_names": methods, "reverse_methods": rev_methods,
        "method_eligible": elig_f, "method_eligible_reverse": elig_r,
        "q_patched_pred": qout, "fp_patched_pred": fout, "patch_norm": pnorm,
        "delta_norm": deltas.norm(dim=1) if nf else torch.zeros(0),
        "pca_endpoint_rank_by_fold": {f: pca[f]["endpoint_rank"] for f in pca},
        "basis_spectra_forward": spectra(dab_q), "basis_spectra_reverse": spectra(dab_f),
        "geometry": geometry, "readout_grad": grad_info, "gates": gates,
    }
    w.save_torch(out / "causal.pt", payload)
    fwd = (qout == fp_pred[flips][:, None]) & elig_f if nf else torch.zeros((0, M), dtype=torch.bool)
    rate = fwd.float().sum(0) / elig_f.float().sum(0).clamp_min(1)
    e = methods.index("pca_endpoint")
    summary = {**base, "status": "PASS",
               "per_method_forward": {m: float(rate[j]) for j, m in enumerate(methods)},
               "per_method_eligible": {m: int(elig_f[:, j].sum()) for j, m in enumerate(methods)},
               "pca_coverage16": float(rate[methods.index("pca_rank16")] / rate[e]) if rate[e] > 0 else None,
               "g_coverage16": float(rate[methods.index("g_r16")] / rate[e]) if "g_r16" in methods and rate[e] > 0 else None,
               "d_coverage16": float(rate[methods.index("d_r16")] / rate[e]) if "d_r16" in methods and rate[e] > 0 else None,
               "geometry": {k: {kk: vv for kk, vv in v.items() if kk != "eig_head"} for k, v in geometry.items()},
               "readout_grad": grad_info, "gates": gates, "causal_sha256": w.sha256_file(out / "causal.pt")}
    w.save_json(out / "summary.json", summary)
    log("cell_summary", **{k: v for k, v in summary.items() if k not in ("per_method_forward", "per_method_eligible", "rows_stats", "geometry")})
    del fc, qc, pca, dab_q, dab_f
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--stage", choices=["rows", "smoke", "full"], required=True)
    args = ap.parse_args()
    cells = job_cells(args.job)
    c0 = cells[0]
    model_tag, pert, cid = c0["model_tag"], c0["perturbation"], c0["condition_id"]
    smoke = args.stage != "full"
    log("job_start", job=args.job, stage=args.stage, cells=[c["cell"] for c in cells], model_tag=model_tag, perturbation=pert)

    import ov_common as ov
    qz = w.loader_quantizer(pert)
    causal, pipe = ov.load_quant_modules(qz)
    qreg = ov.get_quant_registry(qz)
    target = next(x for x in qreg["causal_targets"] if x["condition_id"] == cid)
    if target["model_tag"] != model_tag:
        raise RuntimeError("registry model drift")
    model_entry = next(x for x in qreg["models"] if x["model_tag"] == model_tag)
    tok = w.load_tokenizer(model_entry)

    built, todo = {}, []
    for c in cells:
        out = cell_out(c, args.stage)
        sj = out / "summary.json"
        if args.stage != "rows" and sj.is_file():
            st = json.loads(sj.read_text())
            if st.get("status") == "PASS" or "not_applicable" in st:
                log("cell_skip_existing", cell=c["cell"])
                continue
        rs = build_rows(c, tok, model_entry, smoke, pipe)
        if "not_applicable" in rs:
            log("not_applicable", cell=c["cell"], reason=rs["not_applicable"])
            if args.stage != "rows":
                w.save_json(out / "summary.json", {**c, "stage": args.stage, "not_applicable": rs["not_applicable"]})
            continue
        rows = rs["rows"]
        log("rows_built", cell=c["cell"], experiment=c["experiment"], arm=c["arm"], n=len(rows), stats=rs["stats"])
        if args.stage == "rows":
            log("row_example", cell=c["cell"], row_id=rows[0]["row_id"], cand_ids=rows[0].get("cand_ids"),
                tail=repr(tok.decode(rows[0]["tokens"][-30:])))
            continue
        built[c["cell"]] = rs
        todo.append(c)
    if args.stage == "rows":
        print(f"RS18_ROWS_STAGE_PASS=true job={args.job}", flush=True)
        return
    if not todo:
        print(f"RS18_{args.stage.upper()}_PASS=true job={args.job} (nothing to do)", flush=True)
        return

    qckpt = w.redirect_quantized_checkpoint(qreg, cid)
    fp_model, q_model, noise_info = w.load_models(pert, qreg, target, causal, pipe, model_tag)
    log("models_loaded", gpu=torch.cuda.get_device_name(0), noise=noise_info)
    failed = []
    for c in todo:
        t0 = time.time()
        try:
            run_cell(c, built[c["cell"]], args.stage, fp_model, q_model, pipe, tok, qckpt, noise_info, cell_out(c, args.stage))
            log("cell_done", cell=c["cell"], seconds=round(time.time() - t0))
        except Exception as e:
            import traceback
            traceback.print_exc()
            failed.append(c["cell"])
            log("cell_failed", cell=c["cell"], error=f"{type(e).__name__}: {str(e)[:500]}")
        built.pop(c["cell"], None)
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"RS18 job {args.job}: failed cells {failed}")
    print(f"RS18_{args.stage.upper()}_PASS=true job={args.job}", flush=True)


if __name__ == "__main__":
    main()
