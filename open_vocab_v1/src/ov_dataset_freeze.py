from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer


ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
OV = WS / "open_vocab_v1"
RC = WS / "reviewer_controls_v1"

OUT = OV / "datasets/frozen"
OUT.mkdir(parents=True, exist_ok=True)

REG = json.load(
    open(OV / "registry/source_formal_registry_v1.json")
)

SEED = 4242
N_FOLDS = 5

MODEL_ENTRIES = {
    x["model_tag"]: x
    for x in REG["models"]
}

MODEL_TAGS = list(MODEL_ENTRIES)

assert len(MODEL_TAGS) == 5


# ============================================================
# Utilities
# ============================================================

def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def stable_hash(text: str) -> int:
    s = f"{SEED}|{text}".encode()
    return int(
        hashlib.sha256(s).hexdigest()[:16],
        16,
    )


def stable_fold(row_id: str) -> int:
    return stable_hash(row_id) % N_FOLDS


def dump_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


def dump_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    r,
                    ensure_ascii=False,
                )
                + "\n"
            )


def nonspace_matches(text: str):
    return list(re.finditer(r"\S+", text))


def clean_gsm_solution(text: str) -> str:
    # Remove GSM8K calculator annotations such as
    # <<48/2=24>>, while preserving the visible reasoning.
    text = re.sub(r"<<[^<>]*>>", "", text)
    # Preserve newlines and ordinary spacing otherwise.
    return text.strip()


# ============================================================
# Tokenizer loading
# ============================================================

print("Loading five frozen FP tokenizers...", flush=True)

tokenizers = {}

for tag, m in MODEL_ENTRIES.items():
    tok = AutoTokenizer.from_pretrained(
        m["fp_snapshot"],
        local_files_only=True,
        use_fast=True,
    )

    if not getattr(tok, "is_fast", False):
        raise RuntimeError(
            f"{tag}: fast tokenizer required for offset mapping"
        )

    tokenizers[tag] = tok

    print(
        "TOKENIZER",
        tag,
        type(tok).__name__,
        "vocab_size=",
        len(tok),
        flush=True,
    )


# ============================================================
# Universal tokenizer audit for one raw character target
# ============================================================

def tokenize_target(
    full_text: str,
    target_char_start: int,
):
    """
    Locate the first model token that intersects or begins at the
    frozen raw-character target position.

    Scientific behavior is prediction from the token prefix before
    this target token over the model's full vocabulary.
    """

    if not (0 < target_char_start < len(full_text)):
        return None

    result = {}

    for tag, tok in tokenizers.items():

        enc = tok(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )

        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]

        if not ids:
            return None

        target_pos = None

        for i, (st, en) in enumerate(offsets):
            st = int(st)
            en = int(en)

            # Skip empty/special offset entries.
            if en <= st:
                continue

            # First token whose textual span reaches the target.
            if en > target_char_start:
                target_pos = i
                break

        if target_pos is None:
            return None

        if target_pos <= 0:
            return None

        st, en = offsets[target_pos]

        # A token may include leading whitespace before the raw word
        # boundary, which is valid. It must not end before the target.
        if int(en) <= target_char_start:
            return None

        result[tag] = {
            "context_token_count": int(target_pos),
            "target_token_position": int(target_pos),
            "target_token_id": int(ids[target_pos]),
            "target_token_offset": [
                int(st),
                int(en),
            ],
        }

    return result


def make_row(
    *,
    dataset: str,
    source_id: str,
    position_id: str,
    full_text: str,
    target_char_start: int,
    target_text: str,
    metadata: dict | None = None,
):
    rid = f"{dataset}__{source_id}__{position_id}"

    model_tokens = tokenize_target(
        full_text,
        target_char_start,
    )

    if model_tokens is None:
        return None

    return {
        "id": rid,
        "dataset": dataset,
        "source_id": source_id,
        "position_id": position_id,
        "fold": stable_fold(rid),

        "full_text": full_text,
        "target_char_start": int(target_char_start),
        "target_text": target_text,

        "model_tokens": model_tokens,

        "metadata": metadata or {},
    }


# ============================================================
# 1. LAMBADA
# ============================================================

print("\n=== LAMBADA ===", flush=True)

print(
    "Loading EleutherAI/lambada_openai "
    "config=en split=test...",
    flush=True,
)

lambada = load_dataset(
    "EleutherAI/lambada_openai",
    "en",
    split="test",
    cache_dir=str(ROOT / "hf/datasets"),
)

lambada_fingerprint = str(
    getattr(lambada, "_fingerprint", "")
)

print("LAMBADA_RAW_TEST =", len(lambada))
print("LAMBADA_COLUMNS =", lambada.column_names)
print("LAMBADA_FINGERPRINT =", lambada_fingerprint)

if len(lambada) != 5153:
    raise RuntimeError(
        f"Expected LAMBADA test size 5153, got {len(lambada)}"
    )

lambada_rows = []
lambada_rejected = 0

for i, obj in enumerate(lambada):

    text = str(obj["text"])

    m = re.search(r"\S+\s*$", text)

    if m is None or m.start() <= 0:
        lambada_rejected += 1
        continue

    target = text[m.start():m.end()].rstrip()

    r = make_row(
        dataset="lambada",
        source_id=f"test_{i:05d}",
        position_id="final_word",
        full_text=text,
        target_char_start=m.start(),
        target_text=target,
        metadata={
            "split": "test",
            "config": "en",
            "source_dataset":
                "EleutherAI/lambada_openai",
        },
    )

    if r is None:
        lambada_rejected += 1
    else:
        lambada_rows.append(r)

print(
    "LAMBADA_VALID=",
    len(lambada_rows),
    "REJECTED=",
    lambada_rejected,
)

if len(lambada_rows) != 5153:
    raise RuntimeError(
        "Expected all 5153 LAMBADA rows to survive "
        f"tokenizer audit, got {len(lambada_rows)}"
    )


# ============================================================
# 2. TriviaQA closed-book / no-context
# ============================================================

print("\n=== TRIVIAQA ===", flush=True)

print(
    "Loading mandarjoshi/trivia_qa "
    "config=rc.nocontext split=validation...",
    flush=True,
)

trivia = load_dataset(
    "mandarjoshi/trivia_qa",
    "rc.nocontext",
    split="validation",
    cache_dir=str(ROOT / "hf/datasets"),
)

trivia_fingerprint = str(
    getattr(trivia, "_fingerprint", "")
)

print("TRIVIA_RAW_VALIDATION =", len(trivia))
print("TRIVIA_COLUMNS =", trivia.column_names)
print("TRIVIA_FINGERPRINT =", trivia_fingerprint)

trivia_candidates = []
trivia_rejected = Counter()

for idx, obj in enumerate(trivia):

    q = str(obj["question"]).strip()
    qid = str(
        obj.get("question_id")
        or f"validation_{idx:06d}"
    )

    ans_obj = obj["answer"]

    if not isinstance(ans_obj, dict):
        trivia_rejected["bad_answer_object"] += 1
        continue

    answer = str(
        ans_obj.get("value", "")
    ).strip()

    if not q or not answer:
        trivia_rejected["empty"] += 1
        continue

    # Prefix one space so answer generation begins naturally after
    # "Answer:".
    answer_text = " " + answer

    words = nonspace_matches(answer_text)

    if not words:
        trivia_rejected["no_answer_word"] += 1
        continue

    # Exactly one deterministic answer position per question.
    widx = (
        stable_hash(
            f"trivia_position|{qid}"
        )
        % len(words)
    )

    wm = words[widx]

    base = (
        "Question: "
        + q
        + "\nAnswer:"
    )

    full_text = base + answer_text

    target_char_start = len(base) + wm.start()

    r = make_row(
        dataset="triviaqa",
        source_id=qid,
        position_id=f"answer_word_{widx:03d}",
        full_text=full_text,
        target_char_start=target_char_start,
        target_text=wm.group(0),
        metadata={
            "split": "validation",
            "config": "rc.nocontext",
            "source_dataset":
                "mandarjoshi/trivia_qa",
            "answer_word_index": int(widx),
            "answer_word_count": int(len(words)),
        },
    )

    if r is None:
        trivia_rejected["tokenizer_incompatible"] += 1
        continue

    trivia_candidates.append(r)


# rc.nocontext can contain repeated question IDs.
# Deduplicate BEFORE sampling so every selected row contributes
# one unique factual question.
#
# For duplicate IDs, choose a deterministic representative using
# a content-based hash, rather than depending on source row order.

trivia_compatible_before_dedup = len(trivia_candidates)

by_qid = {}

for r in trivia_candidates:

    qid = r["source_id"]

    tie_break = stable_hash(
        "trivia_dedup|"
        + qid
        + "|"
        + r["full_text"]
    )

    prev = by_qid.get(qid)

    if (
        prev is None
        or tie_break < prev[0]
    ):
        by_qid[qid] = (
            tie_break,
            r,
        )

trivia_candidates = [
    x[1]
    for x in by_qid.values()
]

trivia_duplicate_rows_removed = (
    trivia_compatible_before_dedup
    - len(trivia_candidates)
)

# Select exactly 5000 UNIQUE compatible questions using a frozen
# content-independent hash ranking of question_id.
trivia_candidates.sort(
    key=lambda r: (
        stable_hash(
            "trivia_select|"
            + r["source_id"]
        ),
        r["source_id"],
    )
)

if len(trivia_candidates) < 5000:
    raise RuntimeError(
        "Fewer than 5000 unique tokenizer-compatible "
        "TriviaQA questions: "
        f"{len(trivia_candidates)}"
    )

trivia_rows = trivia_candidates[:5000]

selected_qids = {
    r["source_id"]
    for r in trivia_rows
}

if len(selected_qids) != 5000:
    raise RuntimeError(
        "TriviaQA unique-question selection invariant failed: "
        f"{len(selected_qids)}"
    )

print(
    "TRIVIA_COMPATIBLE_BEFORE_DEDUP =",
    trivia_compatible_before_dedup,
)
print(
    "TRIVIA_DUPLICATE_ROWS_REMOVED =",
    trivia_duplicate_rows_removed,
)
print(
    "TRIVIA_UNIQUE_COMPATIBLE =",
    len(trivia_candidates),
)
print(
    "TRIVIA_SELECTED_UNIQUE =",
    len(trivia_rows),
)
print(
    "TRIVIA_REJECTED =",
    dict(trivia_rejected),
)


# ============================================================
# 3. GSM8K
# ============================================================

print("\n=== GSM8K ===", flush=True)

print(
    "Loading openai/gsm8k "
    "config=main split=test...",
    flush=True,
)

gsm = load_dataset(
    "openai/gsm8k",
    "main",
    split="test",
    cache_dir=str(ROOT / "hf/datasets"),
)

gsm_fingerprint = str(
    getattr(gsm, "_fingerprint", "")
)

print("GSM8K_TEST =", len(gsm))
print("GSM8K_COLUMNS =", gsm.column_names)
print("GSM8K_FINGERPRINT =", gsm_fingerprint)

if len(gsm) != 1319:
    raise RuntimeError(
        f"Expected GSM8K test size 1319, got {len(gsm)}"
    )

gsm_rows = []
gsm_rejected = Counter()

for idx, obj in enumerate(gsm):

    q = str(obj["question"]).strip()
    answer_raw = str(obj["answer"])

    if not q or not answer_raw:
        gsm_rejected["empty"] += 1
        continue

    solution = clean_gsm_solution(
        answer_raw
    )

    marker = solution.rfind("####")

    if marker < 0:
        gsm_rejected["missing_final_marker"] += 1
        continue

    reasoning = solution[:marker].rstrip()
    final_region = solution[marker + 4:]

    reasoning_words = nonspace_matches(reasoning)
    final_words = nonspace_matches(final_region)

    if len(reasoning_words) < 4:
        gsm_rejected["too_short_reasoning"] += 1
        continue

    if not final_words:
        gsm_rejected["missing_final_answer"] += 1
        continue

    n = len(reasoning_words)

    frac_specs = [
        ("reasoning_25", 0.25),
        ("reasoning_50", 0.50),
        ("reasoning_75", 0.75),
    ]

    selected = []

    for name, frac in frac_specs:

        wi = int(
            round(
                (n - 1) * frac
            )
        )

        wi = max(
            0,
            min(n - 1, wi),
        )

        wm = reasoning_words[wi]

        selected.append(
            (
                name,
                wm.start(),
                wm.group(0),
                wi,
            )
        )

    fm = final_words[0]

    selected.append(
        (
            "final_answer",
            marker + 4 + fm.start(),
            fm.group(0),
            None,
        )
    )

    starts = [
        x[1]
        for x in selected
    ]

    if len(set(starts)) != 4:
        gsm_rejected["duplicate_position"] += 1
        continue

    base = (
        "Question: "
        + q
        + "\nAnswer:"
    )

    solution_text = " " + solution
    full_text = base + solution_text

    for name, sol_start, target, wi in selected:

        target_char_start = (
            len(base)
            + 1
            + sol_start
        )

        r = make_row(
            dataset="gsm8k",
            source_id=f"test_{idx:04d}",
            position_id=name,
            full_text=full_text,
            target_char_start=target_char_start,
            target_text=target,
            metadata={
                "split": "test",
                "config": "main",
                "source_dataset":
                    "openai/gsm8k",
                "reasoning_word_index":
                    None
                    if wi is None
                    else int(wi),
                "reasoning_word_count":
                    int(n),
                "calculator_annotations_removed":
                    True,
            },
        )

        if r is None:
            gsm_rejected["tokenizer_incompatible"] += 1
            continue

        gsm_rows.append(r)


# Every retained problem contributes exactly four positions.
gsm_by_source = Counter(
    r["source_id"]
    for r in gsm_rows
)

bad_sources = {
    k: v
    for k, v in gsm_by_source.items()
    if v != 4
}

if bad_sources:

    bad = set(bad_sources)

    gsm_rows = [
        r
        for r in gsm_rows
        if r["source_id"] not in bad
    ]

print(
    "GSM8K_VALID_ROWS =",
    len(gsm_rows),
)
print(
    "GSM8K_VALID_PROBLEMS =",
    len(
        set(
            r["source_id"]
            for r in gsm_rows
        )
    ),
)
print(
    "GSM8K_REJECTED =",
    dict(gsm_rejected),
)

if len(gsm_rows) < 5000:
    raise RuntimeError(
        "Unexpectedly fewer than 5000 GSM8K "
        f"token-decision rows: {len(gsm_rows)}"
    )


# ============================================================
# Final integrity checks
# ============================================================

TASK_ROWS = {
    "lambada": lambada_rows,
    "triviaqa": trivia_rows,
    "gsm8k": gsm_rows,
}

all_ids = []

for task, rows in TASK_ROWS.items():

    ids = [r["id"] for r in rows]

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            f"duplicate IDs in {task}"
        )

    all_ids.extend(ids)

    folds = Counter(
        int(r["fold"])
        for r in rows
    )

    if set(folds) != set(range(5)):
        raise RuntimeError(
            f"missing fold in {task}: {folds}"
        )

    print(
        task,
        "ROWS=",
        len(rows),
        "FOLDS=",
        dict(sorted(folds.items())),
    )

if len(all_ids) != len(set(all_ids)):
    raise RuntimeError(
        "cross-task row ID collision"
    )


# ============================================================
# Token-length summaries
# ============================================================

length_stats = {}

for tag in MODEL_TAGS:

    vals = []

    for rows in TASK_ROWS.values():
        vals.extend(
            int(
                r["model_tokens"][tag][
                    "context_token_count"
                ]
            )
            for r in rows
        )

    vals_sorted = sorted(vals)

    def pct(p):
        j = int(
            round(
                (len(vals_sorted) - 1) * p
            )
        )
        return int(vals_sorted[j])

    length_stats[tag] = {
        "n": len(vals),
        "min": int(vals_sorted[0]),
        "p50": pct(.50),
        "p95": pct(.95),
        "p99": pct(.99),
        "max": int(vals_sorted[-1]),
    }


# ============================================================
# Save frozen data
# ============================================================

for task, rows in TASK_ROWS.items():

    path = OUT / f"{task}.jsonl"

    dump_jsonl(
        path,
        rows,
    )

combined = []

for task in [
    "lambada",
    "triviaqa",
    "gsm8k",
]:
    combined.extend(TASK_ROWS[task])

combined_path = OUT / "all_tasks.jsonl"

dump_jsonl(
    combined_path,
    combined,
)


# ============================================================
# Frozen contract
# ============================================================

manifest = {
    "status": "PASS",
    "protocol_version":
        "open_vocab_v1_dataset_freeze_v1",

    "seed": SEED,
    "crossfit_folds": N_FOLDS,

    "scientific_interface": {
        "type":
            "teacher_forced_full_vocabulary_next_token_decision",
        "candidate_restriction": False,
        "top_k": None,
        "top_p": None,
        "chat_template": False,
        "add_special_tokens": False,
        "use_cache": False,
        "behavior_prediction":
            "argmax over full model vocabulary",
        "token_boundary_definition":
            "first tokenizer token intersecting frozen raw-character target position in full text",
    },

    "tasks": {
        "lambada": {
            "dataset":
                "EleutherAI/lambada_openai",
            "config": "en",
            "split": "test",
            "rows": len(lambada_rows),
            "position_policy":
                "final whitespace-delimited word of each passage",
            "hf_dataset_fingerprint":
                lambada_fingerprint,
        },

        "triviaqa": {
            "dataset":
                "mandarjoshi/trivia_qa",
            "config": "rc.nocontext",
            "split": "validation",
            "rows": len(trivia_rows),
            "unique_questions": 5000,
            "position_policy":
                "one deterministic hashed canonical-answer word position per question",
            "selection_policy":
                "deduplicate question_id deterministically, then hash-rank unique compatible questions; first 5000",
            "hf_dataset_fingerprint":
                trivia_fingerprint,
            "compatible_before_dedup":
                trivia_compatible_before_dedup,
            "duplicate_rows_removed":
                trivia_duplicate_rows_removed,
            "unique_compatible_questions":
                len(trivia_candidates),
        },

        "gsm8k": {
            "dataset": "openai/gsm8k",
            "config": "main",
            "split": "test",
            "rows": len(gsm_rows),
            "unique_problems":
                len(set(
                    r["source_id"]
                    for r in gsm_rows
                )),
            "positions_per_problem": 4,
            "position_policy": [
                "25% reasoning word",
                "50% reasoning word",
                "75% reasoning word",
                "first final-answer word after ####",
            ],
            "calculator_annotation_rule":
                "remove <<...>> annotations before position selection",
            "hf_dataset_fingerprint":
                gsm_fingerprint,
        },
    },

    "task_weighting":
        "equal task weight in all cross-task aggregation",

    "model_tags": MODEL_TAGS,
    "token_length_stats": length_stats,

    "files": {},
}

for task in TASK_ROWS:
    p = OUT / f"{task}.jsonl"
    manifest["files"][task] = {
        "path": str(p),
        "sha256": sha256_file(p),
        "rows": len(TASK_ROWS[task]),
    }

manifest["files"]["all_tasks"] = {
    "path": str(combined_path),
    "sha256": sha256_file(combined_path),
    "rows": len(combined),
}

manifest_path = (
    OV
    / "protocol/"
      "OPEN_VOCAB_DATASET_CONTRACT_v1.json"
)

dump_json(
    manifest_path,
    manifest,
)


# ============================================================
# Human-readable audit
# ============================================================

print()
print("============================================================")
print("OPEN_VOCAB_DATASET_FREEZE_PASS=true")
print("============================================================")

for task in [
    "lambada",
    "triviaqa",
    "gsm8k",
]:
    print(
        f"{task.upper()}_ROWS="
        f"{len(TASK_ROWS[task])}"
    )

print(
    "TOTAL_ROWS=",
    len(combined),
)

print()
print("TOKEN_LENGTH_STATS=")

for k, v in length_stats.items():
    print(k, v)

print()
print(
    "CONTRACT=",
    manifest_path,
)

print(
    "CONTRACT_SHA256=",
    sha256_file(manifest_path),
)

print("============================================================")
