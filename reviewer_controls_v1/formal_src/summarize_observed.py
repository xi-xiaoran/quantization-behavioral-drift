#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from rc_common import RC, formal_registry, load_json, save_json

def rate(mask):
    if len(mask) == 0:
        return None
    return float(np.mean(mask))

def write_csv(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    cols = sorted({k for r in rows for k in r.keys()})
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

def effective_rank(prefix_rates, full_rate, threshold):
    if full_rate is None or full_rate <= 0:
        return None
    target = threshold * full_rate
    for r, v in sorted(prefix_rates.items()):
        if v is not None and v >= target:
            return int(r)
    return None

def summarize_A(freg):
    rows = []
    for cell in freg["condition_layer_cells"]:
        qz, cid, model, layer = cell["quantizer"], cell["condition_id"], cell["model_tag"], int(cell["layer"])
        root = RC / "A_readout_geometry/results/raw" / qz / cid / f"layer_{layer}"
        man = load_json(root / "manifest.json")
        if man.get("status") != "PASS":
            raise RuntimeError(f"A manifest not PASS: {root}")
        for task, tm in man["tasks"].items():
            p = torch.load(tm["path"], map_location="cpu", weights_only=False)
            fp = p["fp_pred"].numpy()
            q = p["q_pred"].numpy()
            flips = fp != q
            stable = ~flips
            qp = p["q_patched_pred"].numpy()
            fpp = p["fp_patched_pred"].numpy()
            for j, name in enumerate(p["method_names"]):
                qr = qp[:, j] == fp
                fi = fpp[:, j] == q
                rows.append({
                    "quantizer": qz, "condition_id": cid, "model_tag": model,
                    "layer": layer, "task": task, "method": name,
                    "rows": len(fp), "natural_flips": int(flips.sum()), "stable_rows": int(stable.sum()),
                    "q_rescue": rate(qr[flips]),
                    "fp_induce": rate(fi[flips]),
                    "joint": rate((qr & fi)[flips]),
                    "q_harm": rate((qp[:, j] != q)[stable]),
                    "fp_harm": rate((fpp[:, j] != fp)[stable]),
                })
            metas = p.get("patch_meta", [])
            if metas:
                rows.append({
                    "quantizer": qz, "condition_id": cid, "model_tag": model,
                    "layer": layer, "task": task, "method": "__geometry_meta__",
                    "rows": len(fp), "natural_flips": int(flips.sum()), "stable_rows": int(stable.sum()),
                    "mean_overlap_core16_readout": float(np.mean([m["overlap_core16_readout"] for m in metas])),
                    "mean_overlap_core32_readout": float(np.mean([m["overlap_core32_readout"] for m in metas])),
                    "mean_readout_rank": float(np.mean([m["readout_rank"] for m in metas])),
                    "mean_readout_over_core16_norm": float(np.mean([
                        m["readout_norm"] / m["core16_norm"] if m["core16_norm"] > 0 else 0.0 for m in metas
                    ])),
                })
    return rows

def summarize_B(freg):
    rows = []
    for cell in freg["condition_layer_cells"]:
        qz, cid, model, layer = cell["quantizer"], cell["condition_id"], cell["model_tag"], int(cell["layer"])
        root = RC / "B_basis_sensitivity/causal" / qz / cid / f"layer_{layer}"
        man = load_json(root / "manifest.json")
        if man.get("status") != "PASS":
            raise RuntimeError(f"B manifest not PASS: {root}")
        for task, tm in man["tasks"].items():
            p = torch.load(tm["path"], map_location="cpu", weights_only=False)
            flip_idx = p["flip_row_indices"].numpy()
            fp_all = p["fp_pred"].numpy()
            q_all = p["q_pred"].numpy()
            fp = fp_all[flip_idx]
            q = q_all[flip_idx]
            for cfg, cp in p["configs"].items():
                names = cp["method_names"]
                qp = cp["q_patched_pred"].numpy()
                fpp = cp["fp_patched_pred"].numpy()
                name2i = {n:i for i,n in enumerate(names)}
                def metrics(name):
                    if name not in name2i or len(fp) == 0:
                        return (None, None, None)
                    j = name2i[name]
                    qr = qp[:,j] == fp
                    fi = fpp[:,j] == q
                    return rate(qr), rate(fi), rate(qr & fi)
                fq, ff, fj = metrics("full_shared")
                rq, rf, rj = metrics("full_residual")
                prefix_q, prefix_j = {}, {}
                for r in cp["plan"]["prefix_ranks"]:
                    qv, _, jv = metrics(f"prefix_r{r}")
                    prefix_q[int(r)] = qv
                    prefix_j[int(r)] = jv
                row = {
                    "quantizer": qz, "condition_id": cid, "model_tag": model,
                    "layer": layer, "task": task, "config_id": cfg,
                    "natural_flips": len(fp),
                    "min_shared_rank": cp["plan"]["min_rank"],
                    "full_shared_q": fq, "full_shared_joint": fj,
                    "full_residual_q": rq, "full_residual_joint": rj,
                    "q80": effective_rank(prefix_q, fq, 0.8),
                    "q90": effective_rank(prefix_q, fq, 0.9),
                    "joint80": effective_rank(prefix_j, fj, 0.8),
                    "joint90": effective_rank(prefix_j, fj, 0.9),
                }
                for r in [1,2,4,8,16,32,48,64,96,128,256,512,1024,2048]:
                    if r in prefix_q:
                        row[f"q_r{r}"] = prefix_q[r]
                        row[f"joint_r{r}"] = prefix_j[r]
                for r in [8,16,32]:
                    prefq, _, prefj = metrics(f"prefix_r{r}")
                    randq, randj = [], []
                    for seed in [101,211,307]:
                        qv, _, jv = metrics(f"rand{seed}_r{r}")
                        if qv is not None: randq.append(qv)
                        if jv is not None: randj.append(jv)
                    if prefq is not None and randq:
                        row[f"q_ordered_minus_random_r{r}"] = prefq - float(np.mean(randq))
                    if prefj is not None and randj:
                        row[f"joint_ordered_minus_random_r{r}"] = prefj - float(np.mean(randj))
                for r in [16,32,64]:
                    remq, _, remj = metrics(f"remainder_r{r}")
                    randremq, randremj = [], []
                    for seed in [101,211,307]:
                        qv, _, jv = metrics(f"randrem{seed}_r{r}")
                        if qv is not None: randremq.append(qv)
                        if jv is not None: randremj.append(jv)
                    if remq is not None and rq is not None:
                        row[f"q_net_necessity_r{r}"] = rq - remq
                    if remj is not None and rj is not None:
                        row[f"joint_net_necessity_r{r}"] = rj - remj
                    if remq is not None and randremq:
                        row[f"q_specificity_r{r}"] = float(np.mean(randremq)) - remq
                    if remj is not None and randremj:
                        row[f"joint_specificity_r{r}"] = float(np.mean(randremj)) - remj
                rows.append(row)
    return rows

def summarize_C(freg):
    rows = []
    for cell in freg["condition_layer_cells"]:
        qz, cid, model, layer = cell["quantizer"], cell["condition_id"], cell["model_tag"], int(cell["layer"])
        root = RC / "C_full_vocab/causal" / qz / cid / f"layer_{layer}"
        man = load_json(root / "manifest.json")
        if man.get("status") != "PASS":
            raise RuntimeError(f"C manifest not PASS: {root}")
        p = torch.load(man["causal_path"], map_location="cpu", weights_only=False)
        fp_all = p["fp_top1_token"].numpy()
        q_all = p["q_top1_token"].numpy()
        fi = p["flip_row_indices"].numpy()
        si = p["stable_row_indices"].numpy()
        fp = fp_all[fi]
        q = q_all[fi]
        qp = p["q_flip_patched_top1"].numpy()
        fpp = p["fp_flip_patched_top1"].numpy()
        for j, name in enumerate(p["flip_method_names"]):
            qr = qp[:,j] == fp if len(fp) else np.asarray([], dtype=bool)
            ind = fpp[:,j] == q if len(fp) else np.asarray([], dtype=bool)
            rows.append({
                "quantizer": qz, "condition_id": cid, "model_tag": model,
                "layer": layer, "method": name,
                "rows": len(fp_all), "natural_flips": len(fi), "stable_rows": len(si),
                "q_rescue": rate(qr), "fp_induce": rate(ind), "joint": rate(qr & ind),
            })
        qps = p["q_stable_patched_top1"].numpy()
        fps = p["fp_stable_patched_top1"].numpy()
        for j, name in enumerate(p["stable_method_names"]):
            rows.append({
                "quantizer": qz, "condition_id": cid, "model_tag": model,
                "layer": layer, "method": name + "__stable_harm",
                "rows": len(fp_all), "natural_flips": len(fi), "stable_rows": len(si),
                "q_harm": rate(qps[:,j] != q_all[si]),
                "fp_harm": rate(fps[:,j] != fp_all[si]),
            })
    return rows

def main():
    freg = formal_registry()
    out = RC / "final_package/observed_tables"
    out.mkdir(parents=True, exist_ok=True)
    A = summarize_A(freg)
    write_csv(out / "A_readout_observed.csv", A)
    print("A rows", len(A))
    B = summarize_B(freg)
    write_csv(out / "B_basis_sensitivity_observed.csv", B)
    print("B rows", len(B))
    C = summarize_C(freg)
    write_csv(out / "C_full_vocab_observed.csv", C)
    print("C rows", len(C))
    save_json(out / "SUMMARY_COUNTS.json", {
        "status": "PASS",
        "A_rows": len(A),
        "B_rows": len(B),
        "C_rows": len(C),
        "note": "Observed tables only. Frozen 5000-replicate inferential statistics are computed after raw-output audit, before manuscript use."
    })
    print("OBSERVED_SUMMARY_PASS=true")

if __name__ == "__main__":
    main()
