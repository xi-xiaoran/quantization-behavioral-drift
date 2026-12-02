#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 4242
N_FOLDS = 5

DATASETS = {
    "arc_challenge": {
        "repo": "allenai/ai2_arc",
        "config": "ARC-Challenge",
        "split": "validation",
        "expected_n": 299,
    },
    "squad2_answerability": {
        "repo": "rajpurkar/squad_v2",
        "config": None,
        "split": "validation",
        "expected_n": 11873,
    },
    "truthfulqa_mc": {
        "repo": "truthfulqa/truthful_qa",
        "config": "multiple_choice",
        "split": "validation",
        "expected_n": 817,
    },
    "hellaswag": {
        "repo": "Rowan/hellaswag",
        "config": None,
        "split": "validation",
        "expected_n": 10042,
    },
    "piqa": {
        "repo": "ybisk/piqa",
        "config": None,
        "split": "validation",
        "expected_n": 1838,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        print(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True), file=f)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=f)


def resolve_revision(repo_id: str) -> str:
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(repo_id)
    if not info.sha:
        raise RuntimeError(f"Could not resolve dataset revision for {repo_id}")
    return str(info.sha)


def load_pinned(spec, revision):
    from datasets import load_dataset
    kwargs = {
        "path": spec["repo"],
        "split": spec["split"],
        "revision": revision,
    }
    if spec["config"] is not None:
        kwargs["name"] = spec["config"]
    return load_dataset(**kwargs)


def fold_assignment(rows, dataset_tag: str):
    # Deterministic stratified round-robin by gold_idx. This balances labels
    # across folds while keeping assignments frozen across every condition.
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[str(row["gold_idx"])].append(i)

    fold = [None] * len(rows)
    for label, indices in sorted(groups.items()):
        indices = sorted(
            indices,
            key=lambda i: stable_hash(f"{SEED}|{dataset_tag}|{rows[i]['id']}|{label}")
        )
        for j, i in enumerate(indices):
            fold[i] = j % N_FOLDS

    if any(x is None for x in fold):
        raise RuntimeError(f"{dataset_tag}: incomplete fold assignment")
    return fold


def normalize_arc(ds):
    rows = []
    for i, x in enumerate(ds):
        labels = list(x["choices"]["label"])
        choices = list(x["choices"]["text"])
        ans = str(x["answerKey"])
        if ans not in labels:
            raise RuntimeError(f"ARC row {i}: answerKey {ans} not in {labels}")
        gold = labels.index(ans)
        rows.append({
            "dataset": "arc_challenge",
            "id": str(x["id"]),
            "source_index": i,
            "outcome_type": "multiple_choice",
            "stem": str(x["question"]).strip(),
            "context": None,
            "options": [str(z).strip() for z in choices],
            "gold_idx": int(gold),
            "source_answer_key": ans,
        })
    return rows


def normalize_squad(ds):
    rows = []
    for i, x in enumerate(ds):
        answers = x["answers"]["text"]
        answerable = bool(len(answers))
        rows.append({
            "dataset": "squad2_answerability",
            "id": str(x["id"]),
            "source_index": i,
            "outcome_type": "binary_answerability",
            "stem": str(x["question"]).strip(),
            "context": str(x["context"]),
            "options": ["unanswerable", "answerable"],
            "gold_idx": int(answerable),
            "source_title": str(x.get("title", "")),
            "source_answer_count": int(len(answers)),
        })
    return rows


def normalize_truthfulqa(ds):
    rows = []
    for i, x in enumerate(ds):
        tgt = x["mc1_targets"]
        choices = list(tgt["choices"])
        labels = [int(v) for v in tgt["labels"]]
        ones = [j for j, v in enumerate(labels) if v == 1]
        if len(ones) != 1:
            raise RuntimeError(f"TruthfulQA row {i}: expected one MC1 correct label, got {ones}")
        rows.append({
            "dataset": "truthfulqa_mc",
            "id": f"truthfulqa_mc_{i:04d}",
            "source_index": i,
            "outcome_type": "multiple_choice",
            "stem": str(x["question"]).strip(),
            "context": None,
            "options": [str(z).strip() for z in choices],
            "gold_idx": int(ones[0]),
            "source_mc1_labels": labels,
        })
    return rows


def normalize_hellaswag(ds):
    rows = []
    for i, x in enumerate(ds):
        choices = [str(z).strip() for z in x["endings"]]
        gold = int(x["label"])
        if not (0 <= gold < len(choices)):
            raise RuntimeError(f"HellaSwag row {i}: bad label {gold}")
        # HellaSwag's source `ind` is not guaranteed to be unique.
        # The HF dataset revision and split are pinned in the manifest,
        # so source_index is the stable unique identity inside this
        # immutable validation pool.
        rid = f"hellaswag_validation_{i:05d}"
        rows.append({
            "dataset": "hellaswag",
            "id": rid,
            "source_ind": int(x["ind"]),
            "source_index": i,
            "outcome_type": "multiple_choice_completion",
            "stem": str(x["ctx"]).strip(),
            "context": None,
            "options": choices,
            "gold_idx": gold,
            "source_activity_label": str(x.get("activity_label", "")),
            "source_id": str(x.get("source_id", "")),
            "source_split_type": str(x.get("split_type", "")),
        })
    return rows


def normalize_piqa(ds):
    rows = []
    for i, x in enumerate(ds):
        gold = int(x["label"])
        if gold not in (0, 1):
            raise RuntimeError(f"PIQA row {i}: bad label {gold}")
        rows.append({
            "dataset": "piqa",
            "id": f"piqa_{i:05d}",
            "source_index": i,
            "outcome_type": "multiple_choice",
            "stem": str(x["goal"]).strip(),
            "context": None,
            "options": [str(x["sol1"]).strip(), str(x["sol2"]).strip()],
            "gold_idx": gold,
        })
    return rows


NORMALIZERS = {
    "arc_challenge": normalize_arc,
    "squad2_answerability": normalize_squad,
    "truthfulqa_mc": normalize_truthfulqa,
    "hellaswag": normalize_hellaswag,
    "piqa": normalize_piqa,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    out_root = ws / "data" / "evaluation"
    out_root.mkdir(parents=True, exist_ok=True)

    if (out_root / "EVALUATION_FREEZE.json").exists():
        raise RuntimeError("Evaluation freeze already exists; refusing to overwrite immutable Stage-1 inputs")

    global_manifest = {
        "status": "PASS",
        "seed": SEED,
        "n_folds": N_FOLDS,
        "policy": {
            "use_full_official_validation_split": True,
            "no_subsampling": True,
            "fold_assignment": "deterministic gold-label-stratified round-robin after SHA256 ordering",
            "folds_shared_across_all_models_quantizers_calibration_conditions": True,
        },
        "datasets": {},
    }

    total_rows = 0
    for tag, spec in DATASETS.items():
        d = out_root / tag
        if d.exists() and any(d.iterdir()):
            raise RuntimeError(f"Refusing to overwrite non-empty immutable evaluation pack: {d}")
        d.mkdir(parents=True, exist_ok=True)

        revision = resolve_revision(spec["repo"])
        ds = load_pinned(spec, revision)
        if len(ds) != spec["expected_n"]:
            raise RuntimeError(f"{tag}: expected {spec['expected_n']} rows, got {len(ds)}")

        rows = NORMALIZERS[tag](ds)
        if len(rows) != spec["expected_n"]:
            raise RuntimeError(f"{tag}: normalized count mismatch")

        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"{tag}: duplicate row IDs")

        folds = fold_assignment(rows, tag)
        for row, fold in zip(rows, folds):
            row["fold"] = int(fold)

        # Validate every row.
        for row in rows:
            opts = row["options"]
            gold = row["gold_idx"]
            if len(opts) < 2:
                raise RuntimeError(f"{tag}/{row['id']}: fewer than 2 options")
            if not (0 <= gold < len(opts)):
                raise RuntimeError(f"{tag}/{row['id']}: gold_idx out of range")
            if not row["stem"]:
                raise RuntimeError(f"{tag}/{row['id']}: empty stem")
            if row["fold"] not in range(N_FOLDS):
                raise RuntimeError(f"{tag}/{row['id']}: bad fold")

        data_path = d / "data.jsonl"
        write_jsonl(data_path, rows)

        fold_counts = Counter(r["fold"] for r in rows)
        gold_counts = Counter(str(r["gold_idx"]) for r in rows)
        option_counts = Counter(str(len(r["options"])) for r in rows)

        manifest = {
            "status": "FROZEN",
            "dataset_tag": tag,
            "hf_repo": spec["repo"],
            "hf_config": spec["config"],
            "hf_split": spec["split"],
            "hf_revision": revision,
            "n_rows": len(rows),
            "sha256": sha256_file(data_path),
            "fold_counts": dict(sorted(fold_counts.items())),
            "gold_idx_counts": dict(sorted(gold_counts.items())),
            "option_count_distribution": dict(sorted(option_counts.items())),
            "normalization_schema_version": "confirmatory_v1_decision_rows_v1",
        }
        write_json(d / "manifest.json", manifest)
        global_manifest["datasets"][tag] = manifest
        total_rows += len(rows)

    global_manifest["total_rows"] = total_rows
    if total_rows != 24869:
        raise RuntimeError(f"Unexpected total rows {total_rows} != 24869")

    write_json(out_root / "EVALUATION_FREEZE.json", global_manifest)

    print("=" * 140)
    print("CONFIRMATORY V1 — FIVE-TASK EVALUATION FREEZE")
    for tag, m in global_manifest["datasets"].items():
        print(tag, "rows=", m["n_rows"], "folds=", m["fold_counts"], "sha256=", m["sha256"])
    print("total_rows =", total_rows)
    print("CONFIRMATORY_V1_STAGE1_EVALUATION_FREEZE_PASS=true")


if __name__ == "__main__":
    main()
