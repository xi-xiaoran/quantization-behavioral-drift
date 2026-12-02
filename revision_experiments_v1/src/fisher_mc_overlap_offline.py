from pathlib import Path
import torch
import csv
import json
import math
import gc
import statistics

WS = Path("/path/to/root/workspace")
NEW = WS / "revision_experiments_v1"
OUT = NEW / "07_summary/reviewer_offline_v1/fisher_mc_overlap"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "llama31_8b_instruct",
    "mistral7b_instruct_v03",
    "mistral_nemo_instruct_2407",
    "qwen25_14b_instruct",
    "qwen25_7b_instruct",
]

RANKS = [16, 32]

PAIRS = [
    ("canonical", "mc1"),
    ("canonical", "mc2"),
    ("mc1", "mc2"),
]

def paths_for(model):
    return {
        "canonical":
            WS / "open_vocab_v1/mechanism_v1/fisher/full" /
            model / "fisher_bases.pt",
        "mc1":
            NEW / "04_fisher_mc_seed/fisher/full/mc1" /
            model / "fisher_bases.pt",
        "mc2":
            NEW / "04_fisher_mc_seed/fisher/full/mc2" /
            model / "fisher_bases.pt",
    }

def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)

def get_layers(obj):
    return sorted(obj["layers"].keys(), key=int)

def get_folds(obj, layer):
    return sorted(obj["layers"][layer].keys(), key=int)

def orth_prefix(B, k):
    if B.ndim != 2:
        raise RuntimeError(f"basis must be matrix, got {tuple(B.shape)}")
    if B.shape[1] < k:
        raise RuntimeError(f"basis rank {B.shape[1]} < requested k={k}")

    # Stored bases are float32. QR removes small storage-induced
    # orthogonality drift before subspace comparison.
    X = B[:, :k].double()
    Q, _ = torch.linalg.qr(X, mode="reduced")

    err = torch.max(torch.abs(
        Q.T @ Q - torch.eye(k, dtype=Q.dtype)
    )).item()

    if err > 1e-9:
        raise RuntimeError(f"post-QR orthogonality failure: {err}")

    return Q, err

def compare(Ba, Bb, k):
    Qa, ea = orth_prefix(Ba, k)
    Qb, eb = orth_prefix(Bb, k)

    s = torch.linalg.svdvals(Qa.T @ Qb)
    s = torch.clamp(s, 0.0, 1.0)
    cos2 = s.square()

    # tr(Pa Pb)/k = mean squared canonical correlation
    overlap = cos2.mean().item()

    # Principal angles in degrees
    angles = torch.rad2deg(torch.acos(s))

    return {
        "projector_overlap": overlap,
        "mean_cos2": cos2.mean().item(),
        "median_cos2": cos2.median().item(),
        "min_cos2": cos2.min().item(),
        "max_cos2": cos2.max().item(),
        "mean_angle_deg": angles.mean().item(),
        "max_angle_deg": angles.max().item(),
        "chordal_distance_normalized":
            math.sqrt(max(0.0, 1.0 - overlap)),
        "post_qr_err_a": ea,
        "post_qr_err_b": eb,
    }

def mean(xs):
    return sum(xs) / len(xs)

def stdev(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0

rows = []
rank_rows = []

for model in MODELS:
    print("=" * 80)
    print("MODEL", model)

    ps = paths_for(model)
    for name, p in ps.items():
        if not p.is_file():
            raise FileNotFoundError(p)

    objs = {name: load(p) for name, p in ps.items()}

    # Metadata compatibility.
    layer_sets = {
        name: tuple(get_layers(obj))
        for name, obj in objs.items()
    }
    if len(set(layer_sets.values())) != 1:
        raise RuntimeError(
            f"{model}: layer mismatch {layer_sets}"
        )

    layers = list(layer_sets["canonical"])
    final_layer = layers[-1]

    print(" layers =", layers, "final =", final_layer)

    for layer in layers:
        fold_sets = {
            name: tuple(get_folds(obj, layer))
            for name, obj in objs.items()
        }
        if len(set(fold_sets.values())) != 1:
            raise RuntimeError(
                f"{model} layer {layer}: fold mismatch {fold_sets}"
            )

        folds = list(fold_sets["canonical"])

        for fold in folds:
            entries = {
                name: objs[name]["layers"][layer][fold]
                for name in objs
            }

            # Fisher95 rank stability.
            ranks95 = {
                name: int(e["fisher95_rank"])
                for name, e in entries.items()
            }

            rank_rows.append({
                "model": model,
                "layer": int(layer),
                "fold": int(fold),
                "is_final_layer": int(layer == final_layer),
                "canonical_rank95": ranks95["canonical"],
                "mc1_rank95": ranks95["mc1"],
                "mc2_rank95": ranks95["mc2"],
                "rank95_mean": mean(list(ranks95.values())),
                "rank95_sd": stdev(list(ranks95.values())),
                "rank95_min": min(ranks95.values()),
                "rank95_max": max(ranks95.values()),
                "rank95_range":
                    max(ranks95.values()) - min(ranks95.values()),
                "canonical_vs_mc1_absdiff":
                    abs(ranks95["canonical"] - ranks95["mc1"]),
                "canonical_vs_mc2_absdiff":
                    abs(ranks95["canonical"] - ranks95["mc2"]),
                "mc1_vs_mc2_absdiff":
                    abs(ranks95["mc1"] - ranks95["mc2"]),
            })

            for a, b in PAIRS:
                Ba = entries[a]["basis"]
                Bb = entries[b]["basis"]

                if Ba.shape[0] != Bb.shape[0]:
                    raise RuntimeError(
                        f"{model}/{layer}/{fold}: ambient dim mismatch "
                        f"{a}{tuple(Ba.shape)} vs {b}{tuple(Bb.shape)}"
                    )

                for k in RANKS:
                    met = compare(Ba, Bb, k)

                    row = {
                        "model": model,
                        "layer": int(layer),
                        "fold": int(fold),
                        "is_final_layer": int(layer == final_layer),
                        "pair": f"{a}__vs__{b}",
                        "rank": k,
                        "ambient_dim": int(Ba.shape[0]),
                        "available_rank_a": int(Ba.shape[1]),
                        "available_rank_b": int(Bb.shape[1]),
                        "fisher95_rank_a":
                            int(entries[a]["fisher95_rank"]),
                        "fisher95_rank_b":
                            int(entries[b]["fisher95_rank"]),
                    }
                    row.update(met)
                    rows.append(row)

    del objs
    gc.collect()

print()
print("comparisons =", len(rows))
print("rank cells =", len(rank_rows))

if len(rows) != 5 * 3 * 5 * 3 * 2:
    raise RuntimeError(
        f"expected 450 comparisons, got {len(rows)}"
    )

if len(rank_rows) != 5 * 3 * 5:
    raise RuntimeError(
        f"expected 75 rank cells, got {len(rank_rows)}"
    )

# ------------------------------------------------------------------
# Cell-level overlap CSV
# ------------------------------------------------------------------
cell_csv = OUT / "FISHER_MC_SUBSPACE_OVERLAP_CELL_LEVEL.csv"
with cell_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# ------------------------------------------------------------------
# Rank stability CSV
# ------------------------------------------------------------------
rank_csv = OUT / "FISHER_MC_RANK95_CELL_LEVEL.csv"
with rank_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rank_rows[0].keys()))
    w.writeheader()
    w.writerows(rank_rows)

# ------------------------------------------------------------------
# Summaries: all layers and final layer
# ------------------------------------------------------------------
summary_rows = []

for scope in ["all_layers", "final_layer"]:
    scoped = rows if scope == "all_layers" \
        else [r for r in rows if r["is_final_layer"] == 1]

    for pair in [f"{a}__vs__{b}" for a,b in PAIRS]:
        for k in RANKS:
            ss = [
                r for r in scoped
                if r["pair"] == pair and r["rank"] == k
            ]

            ovs = [r["projector_overlap"] for r in ss]
            ang = [r["mean_angle_deg"] for r in ss]
            maxang = [r["max_angle_deg"] for r in ss]

            summary_rows.append({
                "scope": scope,
                "pair": pair,
                "rank": k,
                "n_cells": len(ss),
                "overlap_mean": mean(ovs),
                "overlap_sd": stdev(ovs),
                "overlap_min": min(ovs),
                "overlap_max": max(ovs),
                "mean_angle_deg_mean": mean(ang),
                "max_angle_deg_mean": mean(maxang),
            })

summary_csv = OUT / "FISHER_MC_SUBSPACE_OVERLAP_SUMMARY.csv"
with summary_csv.open("w", newline="") as f:
    w = csv.DictWriter(
        f, fieldnames=list(summary_rows[0].keys())
    )
    w.writeheader()
    w.writerows(summary_rows)

# ------------------------------------------------------------------
# Model-level summaries
# ------------------------------------------------------------------
model_rows = []

for model in MODELS:
    for scope in ["all_layers", "final_layer"]:
        ss0 = [
            r for r in rows
            if r["model"] == model
            and (scope == "all_layers" or r["is_final_layer"] == 1)
        ]

        for pair in [f"{a}__vs__{b}" for a,b in PAIRS]:
            for k in RANKS:
                ss = [
                    r for r in ss0
                    if r["pair"] == pair and r["rank"] == k
                ]
                ovs = [r["projector_overlap"] for r in ss]

                model_rows.append({
                    "model": model,
                    "scope": scope,
                    "pair": pair,
                    "rank": k,
                    "n_cells": len(ss),
                    "overlap_mean": mean(ovs),
                    "overlap_sd": stdev(ovs),
                    "overlap_min": min(ovs),
                    "overlap_max": max(ovs),
                })

model_csv = OUT / "FISHER_MC_SUBSPACE_OVERLAP_MODEL_SUMMARY.csv"
with model_csv.open("w", newline="") as f:
    w = csv.DictWriter(
        f, fieldnames=list(model_rows[0].keys())
    )
    w.writeheader()
    w.writerows(model_rows)

# ------------------------------------------------------------------
# Fisher95 rank aggregate summary
# ------------------------------------------------------------------
rank_summary = {}

for scope in ["all_layers", "final_layer"]:
    rr = rank_rows if scope == "all_layers" \
        else [r for r in rank_rows if r["is_final_layer"] == 1]

    rank_summary[scope] = {
        "n_cells": len(rr),
        "canonical_rank95_mean":
            mean([r["canonical_rank95"] for r in rr]),
        "mc1_rank95_mean":
            mean([r["mc1_rank95"] for r in rr]),
        "mc2_rank95_mean":
            mean([r["mc2_rank95"] for r in rr]),
        "rank95_within_cell_range_mean":
            mean([r["rank95_range"] for r in rr]),
        "rank95_within_cell_range_max":
            max(r["rank95_range"] for r in rr),
        "canonical_vs_mc1_absdiff_mean":
            mean([r["canonical_vs_mc1_absdiff"] for r in rr]),
        "canonical_vs_mc2_absdiff_mean":
            mean([r["canonical_vs_mc2_absdiff"] for r in rr]),
        "mc1_vs_mc2_absdiff_mean":
            mean([r["mc1_vs_mc2_absdiff"] for r in rr]),
    }

# ------------------------------------------------------------------
# Final JSON
# ------------------------------------------------------------------
final = {
    "artifact":
        "FISHER_MC_SUBSPACE_OVERLAP_FINAL",
    "status": "PASS",
    "comparison_definition":
        "QR-orthonormalized top-k Fisher bases; "
        "projector_overlap = tr(P_A P_B) / k = mean(cos^2 principal angles)",
    "models": MODELS,
    "ranks": RANKS,
    "pairs": [f"{a}__vs__{b}" for a,b in PAIRS],
    "n_overlap_comparisons": len(rows),
    "n_rank95_cells": len(rank_rows),
    "summary": summary_rows,
    "rank95_summary": rank_summary,
    "files": {
        "cell_level": str(cell_csv),
        "model_summary": str(model_csv),
        "summary": str(summary_csv),
        "rank95_cell_level": str(rank_csv),
    }
}

final_json = OUT / "FISHER_MC_SUBSPACE_OVERLAP_FINAL.json"
final_json.write_text(json.dumps(final, indent=2))

print()
print("=" * 80)
print("GLOBAL SUMMARY")
print("=" * 80)

for r in summary_rows:
    print(
        f"{r['scope']:12s} "
        f"{r['pair']:24s} "
        f"r{r['rank']:<2d} "
        f"n={r['n_cells']:2d} "
        f"overlap={r['overlap_mean']:.6f} "
        f"sd={r['overlap_sd']:.6f} "
        f"min={r['overlap_min']:.6f} "
        f"angle={r['mean_angle_deg_mean']:.3f}deg"
    )

print()
print("=" * 80)
print("FISHER95 RANK STABILITY")
print("=" * 80)
for scope, x in rank_summary.items():
    print(scope, json.dumps(x, sort_keys=True))

print()
print("FILES:")
for p in [cell_csv, model_csv, summary_csv, rank_csv, final_json]:
    print(p)

print()
print("FISHER_MC_OVERLAP_PASS=true")
