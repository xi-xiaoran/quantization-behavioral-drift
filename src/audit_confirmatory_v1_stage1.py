#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

EXPECTED_TASKS = {
    "arc_challenge": 299,
    "squad2_answerability": 11873,
    "truthfulqa_mc": 817,
    "hellaswag": 10042,
    "piqa": 1838,
}
MODELS = (
    "qwen25_7b_instruct",
    "qwen25_14b_instruct",
    "llama31_8b_instruct",
    "mistral7b_instruct_v03",
    "mistral_nemo_instruct_2407",
)
SOURCES = ("c4_v1", "wikitext_v1")
N_FOLDS = 5
N_SEQS = 128
SEQ_LEN = 2048
TOKEN_BUDGET = N_SEQS * SEQ_LEN


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise RuntimeError(f"{path}: blank line at {line_no}")
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise RuntimeError(f"{path}: malformed JSONL at {line_no}") from e
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()

    stage0 = ws / "manifests" / "stage0_audit.log"
    if not stage0.is_file() or "CONFIRMATORY_V1_STAGE0_AUDIT_PASS=true" not in stage0.read_text():
        raise RuntimeError("Stage 0 is not frozen/PASS")

    evfreeze = load_json(ws / "data" / "evaluation" / "EVALUATION_FREEZE.json")
    tokfreeze = load_json(ws / "data" / "calibration" / "tokenized" / "TOKENIZED_CALIBRATION_FREEZE.json")
    if evfreeze.get("status") != "PASS":
        raise RuntimeError("Evaluation freeze not PASS")
    if tokfreeze.get("status") != "PASS":
        raise RuntimeError("Tokenized calibration freeze not PASS")

    eval_total = 0
    eval_audit = {}
    for tag, expected in EXPECTED_TASKS.items():
        d = ws / "data" / "evaluation" / tag
        m = load_json(d / "manifest.json")
        rows = load_jsonl(d / "data.jsonl")
        if len(rows) != expected or m["n_rows"] != expected:
            raise RuntimeError(f"{tag}: row count mismatch")
        if sha256_file(d / "data.jsonl") != m["sha256"]:
            raise RuntimeError(f"{tag}: hash mismatch")
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"{tag}: duplicate IDs")
        folds = Counter(int(r["fold"]) for r in rows)
        if set(folds) != set(range(N_FOLDS)):
            raise RuntimeError(f"{tag}: not all 5 folds represented")
        for r in rows:
            if not (0 <= int(r["gold_idx"]) < len(r["options"])):
                raise RuntimeError(f"{tag}/{r['id']}: bad gold_idx")
            if len(r["options"]) < 2:
                raise RuntimeError(f"{tag}/{r['id']}: too few options")
        eval_total += len(rows)
        eval_audit[tag] = {
            "rows": len(rows),
            "fold_counts": dict(sorted(folds.items())),
            "sha256": m["sha256"],
            "revision": m["hf_revision"],
        }

    if eval_total != 24869:
        raise RuntimeError(f"evaluation total {eval_total} != 24869")

    token_audit = {}
    for model in MODELS:
        token_audit[model] = {}
        for source in SOURCES:
            d = ws / "data" / "calibration" / "tokenized" / model / source
            m = load_json(d / "manifest.json")
            rows = load_jsonl(d / "tokens.jsonl")
            if len(rows) != N_SEQS:
                raise RuntimeError(f"{model}/{source}: rows={len(rows)}")
            if sha256_file(d / "tokens.jsonl") != m["sha256"]:
                raise RuntimeError(f"{model}/{source}: hash mismatch")
            if int(m["exact_token_budget"]) != TOKEN_BUDGET:
                raise RuntimeError(f"{model}/{source}: bad manifest token budget")
            if any(len(r["input_ids"]) != SEQ_LEN for r in rows):
                raise RuntimeError(f"{model}/{source}: non-{SEQ_LEN} sequence")
            if [r["sequence_id"] for r in rows] != list(range(N_SEQS)):
                raise RuntimeError(f"{model}/{source}: sequence IDs invalid")
            token_audit[model][source] = {
                "revision": m["model_revision"],
                "revision_source": m["model_revision_source"],
                "tokenizer_class": m["tokenizer_class"],
                "exact_token_budget": m["exact_token_budget"],
                "sha256": m["sha256"],
                "raw_tokens_available": m["raw_tokens_available_before_truncation"],
            }

        # C4 and WikiText must have exactly identical token budgets for each model.
        if token_audit[model]["c4_v1"]["exact_token_budget"] != token_audit[model]["wikitext_v1"]["exact_token_budget"]:
            raise RuntimeError(f"{model}: calibration token budgets differ")

    report = {
        "status": "PASS",
        "scientific_verdict": "STAGE1_FIVE_MODEL_FIVE_TASK_CONFIRMATORY_INPUTS_FROZEN",
        "legacy_result_reuse": False,
        "evaluation_total_rows": eval_total,
        "evaluation": eval_audit,
        "tokenized_calibration": token_audit,
        "conditions_enabled_next": {
            "models": list(MODELS),
            "tasks": list(EXPECTED_TASKS),
            "calibration_sources": list(SOURCES),
            "quantizer": "GPTQ",
            "weight_bits": 4,
            "activation_bits": 16,
        },
    }
    out = ws / "manifests" / "stage1_audit.json"
    with out.open("w", encoding="utf-8") as f:
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True), file=f)

    print("=" * 150)
    print("CONFIRMATORY GENERALIZATION V1 — STAGE 1 FINAL AUDIT")
    print("evaluation_total_rows =", eval_total)
    for tag, a in eval_audit.items():
        print(tag, "rows=", a["rows"], "folds=", a["fold_counts"], "revision=", a["revision"], "sha256=", a["sha256"])
    print("tokenized_calibration_packs =", len(MODELS) * len(SOURCES))
    for model in MODELS:
        print(
            model,
            "revision=", token_audit[model]["c4_v1"]["revision"],
            "revision_source=", token_audit[model]["c4_v1"]["revision_source"],
            "c4_tokens=", token_audit[model]["c4_v1"]["exact_token_budget"],
            "wiki_tokens=", token_audit[model]["wikitext_v1"]["exact_token_budget"],
        )
    print("legacy_result_reuse = false")
    print("SCIENTIFIC_VERDICT = STAGE1_FIVE_MODEL_FIVE_TASK_CONFIRMATORY_INPUTS_FROZEN")
    print("CONFIRMATORY_V1_STAGE1_AUDIT_PASS=true")


if __name__ == "__main__":
    main()
