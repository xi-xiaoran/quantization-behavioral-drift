#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import csv
import sys

ROOT=Path("/path/to/root")
WS=ROOT/"workspace"
NEW=WS/"revision_experiments_v1"
OUT=NEW/"01_p5_alt_folds/folds"

OUT.mkdir(parents=True,exist_ok=True)

BASE_SEED=4242
ALT_SEEDS=[4243,4244,4245]
N_FOLDS=5

FIXED_TASKS=[
    "arc_challenge",
    "hellaswag",
    "piqa",
    "squad2_answerability",
    "truthfulqa_mc",
]

OPEN_TASKS=[
    "lambada",
    "triviaqa",
    "gsm8k",
]


def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def write_jsonl(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,"w",encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    r,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                +"\n"
            )


# ============================================================
# Canonical readers
# ============================================================

sys.path.insert(
    0,
    str(
        WS/
        "open_vocab_v1/mechanism_v1/src"
    ),
)

from ov_common import read_jsonl


# ============================================================
# Fixed-choice rule
#
# Group by gold_idx.
# Within each label group:
# SHA256(f"{seed}|{dataset_tag}|{row_id}|{label}")
# then round-robin j % 5.
# ============================================================

def fixed_hash(s):
    return hashlib.sha256(
        s.encode("utf-8")
    ).hexdigest()


def fixed_assign(rows,task,seed):

    groups=defaultdict(list)

    for i,r in enumerate(rows):
        groups[str(r["gold_idx"])].append(i)

    fold=[None]*len(rows)

    for label,indices in sorted(groups.items()):

        ordered=sorted(
            indices,
            key=lambda i: fixed_hash(
                f"{seed}|{task}|"
                f"{rows[i]['id']}|{label}"
            ),
        )

        for j,i in enumerate(ordered):
            fold[i]=j % N_FOLDS

    assert all(x is not None for x in fold)

    return fold


# ============================================================
# Open-vocab source-grouped rule
#
# stable_hash(f"{dataset}|{source_id}", seed) % 5
# where stable_hash hashes:
# f"{seed}|{text}"
# ============================================================

def open_hash(text,seed):
    return int(
        hashlib.sha256(
            f"{seed}|{text}".encode()
        ).hexdigest()[:16],
        16,
    )


def open_assign(task,source_id,seed):
    return (
        open_hash(
            f"{task}|{source_id}",
            seed,
        )
        % N_FOLDS
    )


# ============================================================
# Baseline 4242 replay gates + alternate maps
# ============================================================

summary=[]
manifest={
    "status":"PASS",
    "baseline_seed":BASE_SEED,
    "alternate_seeds":ALT_SEEDS,
    "n_folds":N_FOLDS,
    "fixed_choice":{},
    "open_vocab":{},
}


print("="*96)
print("P5 ALTERNATE-FOLD MATERIALIZATION")
print("="*96)


# ------------------------------------------------------------
# Fixed choice
# ------------------------------------------------------------

fixed_total=0

for task in FIXED_TASKS:

    src=(
        WS/
        "data/evaluation"/task/
        "data.jsonl"
    )

    rows=read_jsonl(src)
    fixed_total+=len(rows)

    baseline=fixed_assign(
        rows,
        task,
        BASE_SEED,
    )

    saved=[
        int(r["fold"])
        for r in rows
    ]

    baseline_mismatch=sum(
        int(a!=b)
        for a,b in zip(
            baseline,
            saved,
        )
    )

    if baseline_mismatch:
        raise RuntimeError(
            f"fixed baseline replay failed "
            f"{task}: {baseline_mismatch}"
        )

    task_rec={
        "rows":len(rows),
        "source_path":str(src),
        "source_sha256":
            sha256_file(src),
        "baseline_4242_mismatch":
            baseline_mismatch,
        "alternate":{},
    }

    base_set=baseline

    for seed in ALT_SEEDS:

        folds=fixed_assign(
            rows,
            task,
            seed,
        )

        out=(
            OUT/
            "fixed_choice"/
            f"seed_{seed}"/
            f"{task}.jsonl"
        )

        payload=[
            {
                "id":str(r["id"]),
                "gold_idx":
                    int(r["gold_idx"]),
                "fold":int(f),
            }
            for r,f in zip(
                rows,
                folds,
            )
        ]

        write_jsonl(
            out,
            payload,
        )

        changed=sum(
            int(a!=b)
            for a,b in zip(
                base_set,
                folds,
            )
        )

        # Stratification invariant:
        # within each gold label, fold sizes differ by <= 1.
        balance_ok=True
        groups=defaultdict(list)

        for r,f in zip(rows,folds):
            groups[
                str(r["gold_idx"])
            ].append(int(f))

        for label,fs in groups.items():
            cc=Counter(fs)
            vals=[
                cc.get(k,0)
                for k in range(5)
            ]
            if max(vals)-min(vals)>1:
                balance_ok=False

        if not balance_ok:
            raise RuntimeError(
                f"fixed label balance failed "
                f"{task} seed={seed}"
            )

        task_rec["alternate"][
            str(seed)
        ]={
            "path":str(out),
            "sha256":
                sha256_file(out),
            "fold_counts":
                dict(
                    sorted(
                        Counter(
                            folds
                        ).items()
                    )
                ),
            "changed_vs_4242":
                changed,
            "changed_fraction":
                changed/len(rows),
            "label_stratification_pass":
                True,
        }

        summary.append({
            "regime":"fixed_choice",
            "task":task,
            "seed":seed,
            "rows":len(rows),
            "changed_vs_4242":changed,
            "changed_fraction":
                changed/len(rows),
            "source_leakage":0,
            "balance_pass":True,
            "path":str(out),
            "sha256":
                sha256_file(out),
        })

    manifest[
        "fixed_choice"
    ][task]=task_rec

    print(
        f"FIXED {task:24s}",
        f"N={len(rows):6d}",
        "baseline_mismatch=0",
        "alt_seeds=3",
    )


# ------------------------------------------------------------
# Open vocabulary
# ------------------------------------------------------------

open_total=0

for task in OPEN_TASKS:

    contract=json.load(
        open(
            WS/
            "open_vocab_v1/protocol/"
            "OPEN_VOCAB_DATASET_CONTRACT_v1.json"
        )
    )

    src=Path(
        contract["files"][task]["path"]
    )

    rows=read_jsonl(src)
    open_total+=len(rows)

    saved_path=(
        WS/
        "open_vocab_v1/mechanism_v1/"
        "protocol/folds"/
        f"{task}.jsonl"
    )

    saved_rows=read_jsonl(
        saved_path
    )

    saved_by_id={
        str(r["id"]):
            int(r["analysis_fold"])
        for r in saved_rows
    }

    assert len(saved_by_id)==len(rows)

    baseline=[
        open_assign(
            task,
            str(r["source_id"]),
            BASE_SEED,
        )
        for r in rows
    ]

    baseline_mismatch=sum(
        int(
            f !=
            saved_by_id[
                str(r["id"])
            ]
        )
        for r,f in zip(
            rows,
            baseline,
        )
    )

    if baseline_mismatch:
        raise RuntimeError(
            f"open baseline replay failed "
            f"{task}: {baseline_mismatch}"
        )

    task_rec={
        "rows":len(rows),
        "source_path":str(src),
        "source_sha256":
            sha256_file(src),
        "saved_4242_fold_map":
            str(saved_path),
        "saved_4242_fold_map_sha256":
            sha256_file(saved_path),
        "baseline_4242_mismatch":
            baseline_mismatch,
        "alternate":{},
    }

    for seed in ALT_SEEDS:

        folds=[
            open_assign(
                task,
                str(r["source_id"]),
                seed,
            )
            for r in rows
        ]

        out=(
            OUT/
            "open_vocab"/
            f"seed_{seed}"/
            f"{task}.jsonl"
        )

        payload=[
            {
                "id":str(r["id"]),
                "source_id":
                    str(r["source_id"]),
                "analysis_fold":
                    int(f),
            }
            for r,f in zip(
                rows,
                folds,
            )
        ]

        write_jsonl(
            out,
            payload,
        )

        changed=sum(
            int(a!=b)
            for a,b in zip(
                baseline,
                folds,
            )
        )

        # Source leakage audit.
        sf=defaultdict(set)

        for r,f in zip(
            rows,
            folds,
        ):
            sf[
                str(r["source_id"])
            ].add(int(f))

        leakage=sum(
            int(len(v)!=1)
            for v in sf.values()
        )

        if leakage:
            raise RuntimeError(
                f"source leakage "
                f"{task} seed={seed}: "
                f"{leakage}"
            )

        # Structural source cardinality.
        source_counts=Counter(
            str(r["source_id"])
            for r in rows
        )

        if task=="gsm8k":
            cardinality_ok=(
                len(source_counts)==1316
                and set(
                    source_counts.values()
                )=={4}
            )
        else:
            cardinality_ok=(
                len(source_counts)==len(rows)
                and set(
                    source_counts.values()
                )=={1}
            )

        if not cardinality_ok:
            raise RuntimeError(
                f"source cardinality failed "
                f"{task}"
            )

        task_rec["alternate"][
            str(seed)
        ]={
            "path":str(out),
            "sha256":
                sha256_file(out),
            "fold_counts":
                dict(
                    sorted(
                        Counter(
                            folds
                        ).items()
                    )
                ),
            "changed_vs_4242":
                changed,
            "changed_fraction":
                changed/len(rows),
            "source_examples":
                len(sf),
            "source_leakage":
                leakage,
            "source_cardinality_pass":
                True,
        }

        summary.append({
            "regime":"open_vocab",
            "task":task,
            "seed":seed,
            "rows":len(rows),
            "changed_vs_4242":changed,
            "changed_fraction":
                changed/len(rows),
            "source_leakage":
                leakage,
            "balance_pass":True,
            "path":str(out),
            "sha256":
                sha256_file(out),
        })

    manifest[
        "open_vocab"
    ][task]=task_rec

    print(
        f"OPEN  {task:24s}",
        f"N={len(rows):6d}",
        "baseline_mismatch=0",
        "source_leakage=0",
        "alt_seeds=3",
    )


# ============================================================
# Global hard gates
# ============================================================

if fixed_total != 24869:
    raise RuntimeError(
        f"unexpected fixed total: "
        f"{fixed_total}"
    )

if open_total != 15417:
    raise RuntimeError(
        f"unexpected open total: "
        f"{open_total}"
    )

if len(summary) != (
    (len(FIXED_TASKS)+
     len(OPEN_TASKS))
    *len(ALT_SEEDS)
):
    raise RuntimeError(
        f"unexpected summary count "
        f"{len(summary)}"
    )


# ============================================================
# Summary CSV
# ============================================================

csv_path=OUT/"ALT_FOLD_SUMMARY.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    w=csv.DictWriter(
        f,
        fieldnames=[
            "regime",
            "task",
            "seed",
            "rows",
            "changed_vs_4242",
            "changed_fraction",
            "source_leakage",
            "balance_pass",
            "path",
            "sha256",
        ],
    )

    w.writeheader()
    w.writerows(summary)


# ============================================================
# Manifest
# ============================================================

protocol=(
    NEW/
    "00_protocol/"
    "REVISION_EXPERIMENT_PROTOCOL_v2.json"
)

manifest[
    "campaign_protocol"
]={
    "path":str(protocol),
    "sha256":
        sha256_file(protocol),
}

manifest[
    "fixed_total_rows"
]=fixed_total

manifest[
    "open_total_rows"
]=open_total

manifest[
    "generated_maps"
]=len(summary)

manifest[
    "all_baseline_replays_zero_mismatch"
]=True

manifest[
    "all_open_source_leakage_zero"
]=True

manifest[
    "status"
]="PASS"

mp=OUT/"ALT_FOLD_MANIFEST.json"

mp.write_text(
    json.dumps(
        manifest,
        indent=2,
    )
)

print()
print("="*96)
print("ALT-FOLD FINAL")
print("="*96)
print(
    "fixed_total_rows =",
    fixed_total,
)
print(
    "open_total_rows =",
    open_total,
)
print(
    "generated_maps =",
    len(summary),
)
print(
    "ALT_FOLD_MANIFEST =",
    mp,
)
print(
    "ALT_FOLD_MANIFEST_SHA256 =",
    sha256_file(mp),
)
print(
    "ALT_FOLD_SUMMARY_SHA256 =",
    sha256_file(csv_path),
)
print(
    "P5_ALT_FOLD_MAPS_PASS=true"
)
