from pathlib import Path
from collections import defaultdict
from datetime import datetime
import csv
import hashlib
import json
import math
import shutil
import statistics
import zipfile

import numpy as np
import torch


ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
P2 = WS / "p2_candidate_interface_v1"
REV = WS / "revision_experiments_v1"
MOD = REV / "13_p2_candidate_normalized_spectrum"

RESULTS = MOD / "results"
AUDIT = MOD / "audit"
PROTOCOL = MOD / "protocol"
RELEASES = MOD / "releases"
SRC = MOD / "src"

for p in [RESULTS, AUDIT, PROTOCOL, RELEASES, SRC]:
    p.mkdir(parents=True, exist_ok=True)

ROOTS = {
    "forward_prefix":
        P2 / "causal/canonical_tiev1",
    "reverse_prefix":
        REV / "05_p2_reverse/causal/full",
    "forward_endpoint":
        REV / "09_p2_complete_endpoint/forward/full",
    "reverse_endpoint":
        REV / "09_p2_complete_endpoint/reverse/full",
}

KS = ["2", "4", "16", "128", "full"]

PREFIX_METHODS = [
    "zero",
    "r1", "r2", "r4", "r8", "r16",
    "r32", "r48", "r64", "r96", "r128",
    "r256", "r512", "r1024", "r2048",
]

RANK_METHODS = PREFIX_METHODS[1:]

RANK_VALUES = [
    1, 2, 4, 8, 16,
    32, 48, 64, 96, 128,
    256, 512, 1024, 2048,
]

ENDPOINT_METHODS = ["zero", "endpoint"]

DIRECTIONS = [
    "forward",
    "reverse",
    "bidirectional",
]

EXPECTED_BLOCKS = 75
EXPECTED_NATURAL_FLIPS = 51135
EXPECTED_BLOCK_CELLS = 15750
EXPECTED_ENDPOINT_BLOCK_CELLS = 1125


def die(msg):
    raise RuntimeError(msg)


def load_pt(p):
    try:
        return torch.load(
            p,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            p,
            map_location="cpu",
        )


def arr(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def safe_div(a, b):
    if b == 0:
        return float("nan")
    return float(a) / float(b)


def finite_mean(xs):
    ys = [
        float(x)
        for x in xs
        if x is not None
        and math.isfinite(float(x))
    ]
    if not ys:
        return float("nan")
    return statistics.fmean(ys)


def write_csv(path, rows):
    if not rows:
        die(f"no rows for {path}")

    keys = list(rows[0].keys())

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=keys,
        )
        w.writeheader()
        w.writerows(rows)


def event_counts(prefix_event, endpoint_event, natural):
    p = prefix_event[natural]
    e = endpoint_event[natural]

    n = int(len(p))

    ps = int(p.sum())
    es = int(e.sum())

    both = int(
        np.logical_and(p, e).sum()
    )

    ponly = int(
        np.logical_and(
            p,
            np.logical_not(e),
        ).sum()
    )

    eonly = int(
        np.logical_and(
            np.logical_not(p),
            e,
        ).sum()
    )

    neither = int(
        np.logical_and(
            np.logical_not(p),
            np.logical_not(e),
        ).sum()
    )

    if both + ponly + eonly + neither != n:
        die(
            "four-way event accounting failure: "
            f"{both}+{ponly}+{eonly}+{neither}!={n}"
        )

    if ps != both + ponly:
        die("prefix-success accounting failure")

    if es != both + eonly:
        die("endpoint-success accounting failure")

    prefix_rate = safe_div(ps, n)
    endpoint_rate = safe_div(es, n)

    return {
        "natural_flips": n,

        "prefix_successes": ps,
        "endpoint_successes": es,

        "prefix_endpoint_both": both,
        "prefix_only": ponly,
        "endpoint_only": eonly,
        "neither": neither,

        "prefix_rate": prefix_rate,
        "endpoint_rate": endpoint_rate,

        "normalized_rate":
            safe_div(
                prefix_rate,
                endpoint_rate,
            ),

        "event_retention":
            safe_div(
                both,
                es,
            ),

        "endpoint_given_prefix":
            safe_div(
                both,
                ps,
            ),

        "both_rate":
            safe_div(both, n),

        "prefix_only_rate":
            safe_div(ponly, n),

        "endpoint_only_rate":
            safe_div(eonly, n),

        "neither_rate":
            safe_div(neither, n),
    }


def endpoint_counts(endpoint_event, natural):
    e = endpoint_event[natural]

    n = int(len(e))
    s = int(e.sum())

    return {
        "natural_flips": n,
        "endpoint_successes": s,
        "endpoint_rate":
            safe_div(s, n),
    }


def aggregate_cells(rows, group_keys):
    buckets = defaultdict(list)

    for r in rows:
        key = tuple(
            r[k]
            for k in group_keys
        )
        buckets[key].append(r)

    out = []

    for key, rs in sorted(
        buckets.items(),
        key=lambda x: tuple(
            str(y)
            for y in x[0]
        ),
    ):
        row = {
            k: v
            for k, v in zip(
                group_keys,
                key,
            )
        }

        n = sum(
            int(r["natural_flips"])
            for r in rs
        )

        ps = sum(
            int(r["prefix_successes"])
            for r in rs
        )

        es = sum(
            int(r["endpoint_successes"])
            for r in rs
        )

        both = sum(
            int(r["prefix_endpoint_both"])
            for r in rs
        )

        ponly = sum(
            int(r["prefix_only"])
            for r in rs
        )

        eonly = sum(
            int(r["endpoint_only"])
            for r in rs
        )

        neither = sum(
            int(r["neither"])
            for r in rs
        )

        if both + ponly + eonly + neither != n:
            die(
                f"aggregate four-way accounting "
                f"failed for {key}"
            )

        macro_prefix = finite_mean(
            r["prefix_rate"]
            for r in rs
        )

        macro_endpoint = finite_mean(
            r["endpoint_rate"]
            for r in rs
        )

        row.update({
            "blocks": len(rs),
            "natural_flips_total": n,

            "prefix_successes_total": ps,
            "endpoint_successes_total": es,

            "both_total": both,
            "prefix_only_total": ponly,
            "endpoint_only_total": eonly,
            "neither_total": neither,

            "macro_prefix_rate":
                macro_prefix,

            "macro_endpoint_rate":
                macro_endpoint,

            # Primary intuitive normalized spectrum:
            # ratio of macro rates.
            "macro_normalized_rate":
                safe_div(
                    macro_prefix,
                    macro_endpoint,
                ),

            # Also retain mean of per-block ratios.
            "macro_mean_block_normalized_rate":
                finite_mean(
                    r["normalized_rate"]
                    for r in rs
                ),

            "macro_event_retention":
                finite_mean(
                    r["event_retention"]
                    for r in rs
                ),

            "macro_endpoint_given_prefix":
                finite_mean(
                    r["endpoint_given_prefix"]
                    for r in rs
                ),

            "macro_both_rate":
                finite_mean(
                    r["both_rate"]
                    for r in rs
                ),

            "macro_prefix_only_rate":
                finite_mean(
                    r["prefix_only_rate"]
                    for r in rs
                ),

            "macro_endpoint_only_rate":
                finite_mean(
                    r["endpoint_only_rate"]
                    for r in rs
                ),

            "macro_neither_rate":
                finite_mean(
                    r["neither_rate"]
                    for r in rs
                ),

            "micro_prefix_rate":
                safe_div(ps, n),

            "micro_endpoint_rate":
                safe_div(es, n),

            "micro_normalized_rate":
                safe_div(
                    safe_div(ps, n),
                    safe_div(es, n),
                ),

            "micro_event_retention":
                safe_div(
                    both,
                    es,
                ),

            "micro_endpoint_given_prefix":
                safe_div(
                    both,
                    ps,
                ),

            "micro_both_rate":
                safe_div(both, n),

            "micro_prefix_only_rate":
                safe_div(ponly, n),

            "micro_endpoint_only_rate":
                safe_div(eonly, n),

            "micro_neither_rate":
                safe_div(neither, n),
        })

        out.append(row)

    return out


def aggregate_endpoint(rows, group_keys):
    buckets = defaultdict(list)

    for r in rows:
        key = tuple(
            r[k]
            for k in group_keys
        )
        buckets[key].append(r)

    out = []

    for key, rs in sorted(
        buckets.items(),
        key=lambda x: tuple(
            str(y)
            for y in x[0]
        ),
    ):
        row = {
            k: v
            for k, v in zip(
                group_keys,
                key,
            )
        }

        n = sum(
            int(r["natural_flips"])
            for r in rs
        )

        s = sum(
            int(r["endpoint_successes"])
            for r in rs
        )

        row.update({
            "blocks": len(rs),

            "natural_flips_total": n,

            "endpoint_successes_total": s,

            "macro_endpoint_rate":
                finite_mean(
                    r["endpoint_rate"]
                    for r in rs
                ),

            "micro_endpoint_rate":
                safe_div(s, n),
        })

        out.append(row)

    return out


# ============================================================
# INPUT DISCOVERY + EXACT CARTESIAN PATH AUDIT
# ============================================================

print(
    "===== P2 NORMALIZED SPECTRUM: INPUT AUDIT ====="
)

sets = {}

for role, root in ROOTS.items():
    rel = {
        p.relative_to(root)
        for p in root.rglob("*.pt")
    }

    sets[role] = rel

    print(
        role,
        "files=",
        len(rel),
    )

base = sets["forward_prefix"]

if len(base) != EXPECTED_BLOCKS:
    die(
        f"forward-prefix block count "
        f"{len(base)} != {EXPECTED_BLOCKS}"
    )

for role, s in sets.items():
    if s != base:
        die(
            f"relative-path Cartesian mismatch "
            f"for {role}: "
            f"missing={len(base-s)} "
            f"extra={len(s-base)}"
        )

print(
    "RELATIVE_PATH_CARTESIAN_PASS=true"
)


# ============================================================
# INPUT SHA MANIFEST
# ============================================================

input_manifest = []

for rel in sorted(base):
    for role, root in ROOTS.items():
        p = root / rel

        input_manifest.append({
            "role": role,
            "relative_path": str(rel),
            "absolute_path": str(p),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

write_csv(
    AUDIT / "input_artifacts.csv",
    input_manifest,
)

if len(input_manifest) != 300:
    die(
        f"input artifact manifest count "
        f"{len(input_manifest)} != 300"
    )


# ============================================================
# FULL OFFLINE CARTESIAN COMPUTATION
# ============================================================

block_cells = []
endpoint_block_cells = []
block_audit = []

natural_total = 0

seen_conditions = set()
seen_models = set()
seen_tasks = set()
seen_quantizers = set()

for bi, rel in enumerate(
    sorted(base),
    1,
):
    paths = {
        role: root / rel
        for role, root in ROOTS.items()
    }

    F = load_pt(
        paths["forward_prefix"]
    )

    R = load_pt(
        paths["reverse_prefix"]
    )

    EF = load_pt(
        paths["forward_endpoint"]
    )

    ER = load_pt(
        paths["reverse_endpoint"]
    )

    objs = {
        "F": F,
        "R": R,
        "EF": EF,
        "ER": ER,
    }

    # --------------------------------------------
    # Exact metadata identity.
    # --------------------------------------------
    for key in [
        "quantizer",
        "condition_id",
        "model_tag",
        "task",
        "layer",
    ]:
        vals = [
            x[key]
            for x in objs.values()
        ]

        if len(set(vals)) != 1:
            die(
                f"{rel}: metadata mismatch "
                f"{key}: {vals}"
            )

    for key in [
        "row_ids",
        "folds",
    ]:
        ref = F[key]

        for name, x in objs.items():
            if x[key] != ref:
                die(
                    f"{rel}: {key} mismatch "
                    f"F vs {name}"
                )

    gi = arr(
        F["global_indices"]
    )

    for name, x in objs.items():
        if not np.array_equal(
            arr(x["global_indices"]),
            gi,
        ):
            die(
                f"{rel}: global_indices "
                f"mismatch {name}"
            )

    shas = [
        x["candidate_mask_sha256"]
        for x in objs.values()
    ]

    if len(set(shas)) != 1:
        die(
            f"{rel}: candidate-mask "
            "SHA mismatch"
        )

    fp = arr(
        F["fp_full_pred"]
    ).astype(np.int64)

    q = arr(
        F["q_full_pred"]
    ).astype(np.int64)

    nrows = len(F["row_ids"])

    if fp.shape != (nrows,):
        die(
            f"{rel}: FP shape {fp.shape}"
        )

    if q.shape != (nrows,):
        die(
            f"{rel}: Q shape {q.shape}"
        )

    for name, x in objs.items():
        if not np.array_equal(
            arr(x["fp_full_pred"]),
            fp,
        ):
            die(
                f"{rel}: FP baseline "
                f"mismatch {name}"
            )

        if not np.array_equal(
            arr(x["q_full_pred"]),
            q,
        ):
            die(
                f"{rel}: Q baseline "
                f"mismatch {name}"
            )

    if list(F["methods"]) != PREFIX_METHODS:
        die(
            f"{rel}: forward method grid mismatch"
        )

    if list(R["methods"]) != PREFIX_METHODS:
        die(
            f"{rel}: reverse method grid mismatch"
        )

    if list(EF["methods"]) != ENDPOINT_METHODS:
        die(
            f"{rel}: forward endpoint "
            "method grid mismatch"
        )

    if list(ER["methods"]) != ENDPOINT_METHODS:
        die(
            f"{rel}: reverse endpoint "
            "method grid mismatch"
        )

    natural = (
        fp != q
    )

    nflip = int(
        natural.sum()
    )

    if nflip <= 0:
        die(
            f"{rel}: zero natural flips"
        )

    natural_total += nflip

    quantizer = F["quantizer"]
    condition = F["condition_id"]
    model = F["model_tag"]
    task = F["task"]
    layer = int(F["layer"])

    seen_quantizers.add(quantizer)
    seen_conditions.add(condition)
    seen_models.add(model)
    seen_tasks.add(task)

    block_id = str(
        rel.with_suffix("")
    )

    # --------------------------------------------
    # K Cartesian product.
    # --------------------------------------------
    for K in KS:

        for name, x, width in [
            ("F", F, 15),
            ("R", R, 15),
            ("EF", EF, 2),
            ("ER", ER, 2),
        ]:
            if set(x["predictions"]) != set(KS):
                die(
                    f"{rel}: K keys mismatch {name}"
                )

            z = arr(
                x["predictions"][K]
            )

            if z.shape != (nrows, width):
                die(
                    f"{rel}: {name} K={K} "
                    f"shape {z.shape} "
                    f"!= {(nrows,width)}"
                )

        PF = arr(
            F["predictions"][K]
        ).astype(np.int64)

        PR = arr(
            R["predictions"][K]
        ).astype(np.int64)

        PEF = arr(
            EF["predictions"][K]
        ).astype(np.int64)

        PER = arr(
            ER["predictions"][K]
        ).astype(np.int64)

        # Exact zero-operation identity.
        if not np.array_equal(
            PF[:, 0],
            PEF[:, 0],
        ):
            die(
                f"{rel}: forward zero mismatch "
                f"K={K}"
            )

        if not np.array_equal(
            PR[:, 0],
            PER[:, 0],
        ):
            die(
                f"{rel}: reverse zero mismatch "
                f"K={K}"
            )

        # Complete endpoint success events.
        EF_event = (
            PEF[:, 1] == fp
        )

        ER_event = (
            PER[:, 1] == q
        )

        EBI_event = np.logical_and(
            EF_event,
            ER_event,
        )

        endpoint_events = {
            "forward": EF_event,
            "reverse": ER_event,
            "bidirectional": EBI_event,
        }

        # Store endpoint block once per K/direction.
        for direction in DIRECTIONS:
            ec = endpoint_counts(
                endpoint_events[direction],
                natural,
            )

            endpoint_block_cells.append({
                "block_id": block_id,
                "quantizer": quantizer,
                "condition_id": condition,
                "model_tag": model,
                "task": task,
                "layer": layer,
                "K": K,
                "direction": direction,
                **ec,
            })

        # Prefix ranks.
        for j, (
            method,
            rank,
        ) in enumerate(
            zip(
                RANK_METHODS,
                RANK_VALUES,
            ),
            start=1,
        ):
            F_event = (
                PF[:, j] == fp
            )

            R_event = (
                PR[:, j] == q
            )

            BI_event = np.logical_and(
                F_event,
                R_event,
            )

            prefix_events = {
                "forward": F_event,
                "reverse": R_event,
                "bidirectional": BI_event,
            }

            for direction in DIRECTIONS:
                c = event_counts(
                    prefix_events[direction],
                    endpoint_events[direction],
                    natural,
                )

                block_cells.append({
                    "block_id": block_id,
                    "quantizer": quantizer,
                    "condition_id": condition,
                    "model_tag": model,
                    "task": task,
                    "layer": layer,
                    "K": K,
                    "rank_method": method,
                    "rank": rank,
                    "direction": direction,
                    **c,
                })

    block_audit.append({
        "block_id": block_id,
        "quantizer": quantizer,
        "condition_id": condition,
        "model_tag": model,
        "task": task,
        "layer": layer,
        "saved_rows": nrows,
        "natural_flips": nflip,
        "candidate_mask_sha256":
            F["candidate_mask_sha256"],
        "forward_prefix_sha256":
            sha256_file(
                paths["forward_prefix"]
            ),
        "reverse_prefix_sha256":
            sha256_file(
                paths["reverse_prefix"]
            ),
        "forward_endpoint_sha256":
            sha256_file(
                paths["forward_endpoint"]
            ),
        "reverse_endpoint_sha256":
            sha256_file(
                paths["reverse_endpoint"]
            ),
    })

    if bi <= 3:
        print(
            "PASS_BLOCK",
            block_id,
            "rows=",
            nrows,
            "natural=",
            nflip,
        )


# ============================================================
# HARD STRUCTURAL ACCEPTANCE
# ============================================================

if len(block_audit) != 75:
    die(
        f"block audit count "
        f"{len(block_audit)} != 75"
    )

if natural_total != EXPECTED_NATURAL_FLIPS:
    die(
        f"natural flips total "
        f"{natural_total} "
        f"!= {EXPECTED_NATURAL_FLIPS}"
    )

if len(block_cells) != EXPECTED_BLOCK_CELLS:
    die(
        f"block cells "
        f"{len(block_cells)} "
        f"!= {EXPECTED_BLOCK_CELLS}"
    )

if len(endpoint_block_cells) != EXPECTED_ENDPOINT_BLOCK_CELLS:
    die(
        f"endpoint cells "
        f"{len(endpoint_block_cells)} "
        f"!= {EXPECTED_ENDPOINT_BLOCK_CELLS}"
    )

if seen_quantizers != {
    "awq",
    "gptq",
    "rtn",
}:
    die(
        f"quantizer set mismatch "
        f"{seen_quantizers}"
    )

if len(seen_conditions) != 25:
    die(
        f"condition count "
        f"{len(seen_conditions)} != 25"
    )

if len(seen_models) != 5:
    die(
        f"model count "
        f"{len(seen_models)} != 5"
    )

if seen_tasks != {
    "gsm8k",
    "lambada",
    "triviaqa",
}:
    die(
        f"task set mismatch "
        f"{seen_tasks}"
    )

print()
print(
    "BLOCK_CARTESIAN_AUDIT_PASS=true"
)


# ============================================================
# AGGREGATIONS
# ============================================================

overall = aggregate_cells(
    block_cells,
    [
        "K",
        "rank",
        "direction",
    ],
)

by_quantizer = aggregate_cells(
    block_cells,
    [
        "quantizer",
        "K",
        "rank",
        "direction",
    ],
)

by_model = aggregate_cells(
    block_cells,
    [
        "model_tag",
        "K",
        "rank",
        "direction",
    ],
)

by_task = aggregate_cells(
    block_cells,
    [
        "task",
        "K",
        "rank",
        "direction",
    ],
)

by_condition = aggregate_cells(
    block_cells,
    [
        "condition_id",
        "K",
        "rank",
        "direction",
    ],
)

endpoint_overall = aggregate_endpoint(
    endpoint_block_cells,
    [
        "K",
        "direction",
    ],
)

if len(overall) != 210:
    die(
        f"overall rows {len(overall)} != 210"
    )

if len(by_quantizer) != 630:
    die(
        f"quantizer rows "
        f"{len(by_quantizer)} != 630"
    )

if len(by_model) != 1050:
    die(
        f"model rows "
        f"{len(by_model)} != 1050"
    )

if len(by_task) != 630:
    die(
        f"task rows "
        f"{len(by_task)} != 630"
    )

if len(by_condition) != 5250:
    die(
        f"condition rows "
        f"{len(by_condition)} != 5250"
    )

if len(endpoint_overall) != 15:
    die(
        f"endpoint overall rows "
        f"{len(endpoint_overall)} != 15"
    )

print(
    "AGGREGATION_CARTESIAN_AUDIT_PASS=true"
)


# ============================================================
# SAVE TABLES
# ============================================================

write_csv(
    RESULTS / "block_cells.csv",
    block_cells,
)

write_csv(
    RESULTS / "endpoint_block_cells.csv",
    endpoint_block_cells,
)

write_csv(
    RESULTS / "overall_spectrum.csv",
    overall,
)

write_csv(
    RESULTS / "by_quantizer_spectrum.csv",
    by_quantizer,
)

write_csv(
    RESULTS / "by_model_spectrum.csv",
    by_model,
)

write_csv(
    RESULTS / "by_task_spectrum.csv",
    by_task,
)

write_csv(
    RESULTS / "by_condition_spectrum.csv",
    by_condition,
)

write_csv(
    RESULTS / "endpoint_overall.csv",
    endpoint_overall,
)

write_csv(
    AUDIT / "block_audit.csv",
    block_audit,
)


# ============================================================
# KEY SLICES
# ============================================================

endpoint_lookup = {
    (
        r["K"],
        r["direction"],
    ): r
    for r in endpoint_overall
}

overall_lookup = {
    (
        r["K"],
        int(r["rank"]),
        r["direction"],
    ): r
    for r in overall
}

key_rows = []

for K in KS:
    for direction in DIRECTIONS:
        ep = endpoint_lookup[
            (K, direction)
        ]

        for rank in [
            16,
            2048,
        ]:
            r = overall_lookup[
                (K, rank, direction)
            ]

            key_rows.append({
                "K": K,
                "direction": direction,
                "rank": rank,

                "macro_prefix_rate":
                    r["macro_prefix_rate"],

                "macro_endpoint_rate":
                    ep["macro_endpoint_rate"],

                "macro_normalized_rate":
                    safe_div(
                        r["macro_prefix_rate"],
                        ep["macro_endpoint_rate"],
                    ),

                "macro_event_retention":
                    r["macro_event_retention"],

                "macro_endpoint_given_prefix":
                    r["macro_endpoint_given_prefix"],

                "micro_prefix_rate":
                    r["micro_prefix_rate"],

                "micro_endpoint_rate":
                    ep["micro_endpoint_rate"],

                "micro_normalized_rate":
                    safe_div(
                        r["micro_prefix_rate"],
                        ep["micro_endpoint_rate"],
                    ),

                "micro_event_retention":
                    r["micro_event_retention"],

                "micro_endpoint_given_prefix":
                    r["micro_endpoint_given_prefix"],
            })

write_csv(
    RESULTS / "key_slices_r16_r2048.csv",
    key_rows,
)


# ============================================================
# FINAL ACCEPTANCE
# ============================================================

acceptance = {
    "status": "PASS",

    "module":
        "13_p2_candidate_normalized_spectrum",

    "computation":
        "offline_saved_predictions_only",

    "model_forward_required": False,

    "inputs": {
        "forward_prefix":
            str(ROOTS["forward_prefix"]),

        "reverse_prefix":
            str(ROOTS["reverse_prefix"]),

        "forward_endpoint":
            str(ROOTS["forward_endpoint"]),

        "reverse_endpoint":
            str(ROOTS["reverse_endpoint"]),
    },

    "counts": {
        "input_pt_files": 300,

        "condition_task_blocks": 75,

        "conditions": 25,

        "tasks": 3,

        "candidate_K_values": 5,

        "prefix_ranks": 14,

        "directions": 3,

        "block_level_cartesian_cells":
            len(block_cells),

        "endpoint_block_cells":
            len(endpoint_block_cells),

        "natural_flip_rows":
            natural_total,

        "overall_rows":
            len(overall),

        "by_quantizer_rows":
            len(by_quantizer),

        "by_model_rows":
            len(by_model),

        "by_task_rows":
            len(by_task),

        "by_condition_rows":
            len(by_condition),
    },

    "definitions": {
        "population":
            "frozen FP prediction != frozen Q prediction",

        "normalized_rate":
            "prefix success rate / complete endpoint success rate",

        "event_retention":
            "P(prefix success | endpoint success)",

        "endpoint_given_prefix":
            "P(endpoint success | prefix success)",

        "four_way":
            [
                "both",
                "prefix_only",
                "endpoint_only",
                "neither",
            ],
    },

    "acceptance_basis":
        "structural and accounting invariants only; no scientific effect-size threshold",
}

(
    AUDIT / "FINAL_ACCEPTANCE.json"
).write_text(
    json.dumps(
        acceptance,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


# ============================================================
# README WITH COMPUTED KEY TABLE
# ============================================================

lines = []

lines.append(
    "P2 CANDIDATE-SPECIFIC NORMALIZED CAUSAL SPECTRUM"
)
lines.append("=" * 49)
lines.append("")
lines.append("Status: PASS")
lines.append("")
lines.append(
    "This release links the complete P2 prefix spectra to the "
    "row-aligned complete endpoint for every condition, task, "
    "candidate cardinality K, rank and causal direction."
)
lines.append("")
lines.append(
    "Cartesian coverage: "
    "75 blocks x 5 K x 14 ranks x 3 directions "
    "= 15,750 block-level cells."
)
lines.append("")
lines.append(
    "No model forward pass was used. "
    "All quantities are recomputed offline from saved predictions."
)
lines.append("")
lines.append("Definitions")
lines.append("-----------")
lines.append(
    "Normalized rate = prefix success rate / endpoint success rate."
)
lines.append(
    "EventRetention = P(prefix success | endpoint success)."
)
lines.append(
    "EndpointGivenPrefix = P(endpoint success | prefix success)."
)
lines.append("")
lines.append("Key macro slices")
lines.append("----------------")
lines.append(
    "Rates below are percentages; Norm and Retention are fractions."
)
lines.append("")

header = (
    f"{'K':>5} "
    f"{'Dir':>13} "
    f"{'Rank':>6} "
    f"{'Prefix%':>9} "
    f"{'Endpoint%':>10} "
    f"{'Norm':>8} "
    f"{'Retain':>8}"
)

lines.append(header)

for r in key_rows:
    lines.append(
        f"{str(r['K']):>5} "
        f"{r['direction']:>13} "
        f"{int(r['rank']):>6} "
        f"{100*r['macro_prefix_rate']:>9.2f} "
        f"{100*r['macro_endpoint_rate']:>10.2f} "
        f"{r['macro_normalized_rate']:>8.4f} "
        f"{r['macro_event_retention']:>8.4f}"
    )

lines.append("")
lines.append("Files")
lines.append("-----")

for name in [
    "results/block_cells.csv",
    "results/endpoint_block_cells.csv",
    "results/overall_spectrum.csv",
    "results/by_quantizer_spectrum.csv",
    "results/by_model_spectrum.csv",
    "results/by_task_spectrum.csv",
    "results/by_condition_spectrum.csv",
    "results/endpoint_overall.csv",
    "results/key_slices_r16_r2048.csv",
    "audit/input_artifacts.csv",
    "audit/block_audit.csv",
    "audit/FINAL_ACCEPTANCE.json",
    "protocol/PROTOCOL_v1.txt",
]:
    lines.append(name)

(
    MOD / "README_FINAL.txt"
).write_text(
    "\n".join(lines)
    + "\n"
)


# ============================================================
# RELEASE STAGING
# ============================================================

release_name = (
    "p2_candidate_normalized_spectrum_v1_FINAL_20260920"
)

stage = RELEASES / release_name

zip_path = RELEASES / (
    release_name + ".zip"
)

if stage.exists():
    shutil.rmtree(stage)

stage.mkdir(
    parents=True,
    exist_ok=True,
)

for dirname in [
    "results",
    "audit",
    "protocol",
    "src",
]:
    shutil.copytree(
        MOD / dirname,
        stage / dirname,
    )

shutil.copy2(
    MOD / "README_FINAL.txt",
    stage / "README_FINAL.txt",
)


# ============================================================
# COPY LIGHTWEIGHT INPUT MANIFESTS
# ============================================================

imroot = (
    stage / "input_condition_manifests"
)

for role, root in ROOTS.items():
    for p in root.rglob("manifest.json"):
        rel = p.relative_to(root)
        dst = imroot / role / rel
        dst.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        shutil.copy2(
            p,
            dst,
        )


# ============================================================
# CONTENT CHECKSUMS
# ============================================================

checksum_lines = []

for p in sorted(
    stage.rglob("*")
):
    if not p.is_file():
        continue

    if p.name == "CONTENT_SHA256.txt":
        continue

    checksum_lines.append(
        f"{sha256_file(p)}  "
        f"{p.relative_to(stage)}"
    )

(
    stage / "CONTENT_SHA256.txt"
).write_text(
    "\n".join(checksum_lines)
    + "\n"
)


# ============================================================
# ZIP
# ============================================================

if zip_path.exists():
    zip_path.unlink()

with zipfile.ZipFile(
    zip_path,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6,
) as z:

    for p in sorted(
        stage.rglob("*")
    ):
        if not p.is_file():
            continue

        arc = (
            Path(release_name)
            / p.relative_to(stage)
        )

        z.write(
            p,
            arcname=str(arc),
        )


# ============================================================
# ZIP CONTENT VERIFICATION
# ============================================================

with zipfile.ZipFile(
    zip_path,
    "r",
) as z:
    names = set(
        z.namelist()
    )

    for p in stage.rglob("*"):
        if not p.is_file():
            continue

        arc = str(
            Path(release_name)
            / p.relative_to(stage)
        )

        if arc not in names:
            die(
                f"ZIP missing {arc}"
            )

zip_sha = sha256_file(
    zip_path
)

sha_path = Path(
    str(zip_path) + ".sha256"
)

sha_path.write_text(
    f"{zip_sha}  "
    f"{zip_path.name}\n"
)

(
    MOD / "DONE_FROZEN_CLOSED.txt"
).write_text(
    "P2 candidate-specific normalized spectrum "
    "completed, audited and packaged.\n"
)


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print()
print(
    "===== P2 NORMALIZED SPECTRUM: KEY MACRO RESULTS ====="
)

print(
    f"{'K':>5} "
    f"{'Dir':>13} "
    f"{'Rank':>6} "
    f"{'Prefix%':>9} "
    f"{'Endpoint%':>10} "
    f"{'Norm':>8} "
    f"{'Retain':>8} "
    f"{'EP|Pref':>8}"
)

for r in key_rows:
    print(
        f"{str(r['K']):>5} "
        f"{r['direction']:>13} "
        f"{int(r['rank']):>6} "
        f"{100*r['macro_prefix_rate']:>9.2f} "
        f"{100*r['macro_endpoint_rate']:>10.2f} "
        f"{r['macro_normalized_rate']:>8.4f} "
        f"{r['macro_event_retention']:>8.4f} "
        f"{r['macro_endpoint_given_prefix']:>8.4f}"
    )

print()
print(
    "===== FINAL ACCEPTANCE ====="
)

print(
    "P2_NORMALIZED_FINAL_ACCEPTANCE=PASS"
)

print(
    "input_pt_files=300/300"
)

print(
    "blocks=75/75"
)

print(
    "natural_flips=51135/51135"
)

print(
    "block_cells=15750/15750"
)

print(
    "endpoint_block_cells=1125/1125"
)

print(
    "overall_rows=210/210"
)

print(
    "by_quantizer_rows=630/630"
)

print(
    "by_model_rows=1050/1050"
)

print(
    "by_task_rows=630/630"
)

print(
    "by_condition_rows=5250/5250"
)

print(
    "MODEL_FORWARD_REQUIRED=false"
)

print(
    "ZIP_VERIFY_PASS=true"
)

print(
    "release_zip=",
    zip_path,
)

print(
    "release_sha256=",
    zip_sha,
)

print(
    "release_size_bytes=",
    zip_path.stat().st_size,
)

print(
    "MODULE13_DONE_FROZEN_CLOSED=true"
)
