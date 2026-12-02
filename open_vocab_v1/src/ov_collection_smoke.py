#!/usr/bin/env python3
from __future__ import annotations

import gc
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
OV = WS / "open_vocab_v1"

SNAP = OV / "src/source_snapshot"

# Reuse the frozen, hash-recorded helper snapshot.
sys.path.insert(0, str(SNAP))
import rc_common as rc  # noqa: E402


CONDITION_ID = (
    "gptq-w4a16-g128__"
    "qwen25_7b_instruct__"
    "calib-c4_v1"
)

MODEL_TAG = "qwen25_7b_instruct"
QUANTIZER = "gptq"

TASKS = [
    "lambada",
    "triviaqa",
    "gsm8k",
]

ROWS_PER_FOLD = 4
BATCH_SIZE = 4

OUT = OV / "collection/smoke_qwen7_gptq_c4"


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path):
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def save_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def save_torch(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


# ============================================================
# Frozen dataset contract
# ============================================================

contract_path = (
    OV
    / "protocol/"
      "OPEN_VOCAB_DATASET_CONTRACT_v1.json"
)

expected_contract_sha = (
    "660ef18256b5c00563317c9f25a28bc"
    "723b52cb3bfdee18bddd4fa83d7c02735"
)

actual_contract_sha = rc.sha256_file(
    contract_path
)

if actual_contract_sha != expected_contract_sha:
    raise RuntimeError(
        "dataset contract SHA drift: "
        f"{actual_contract_sha}"
    )

contract = read_json(contract_path)

if contract.get("status") != "PASS":
    raise RuntimeError(
        "dataset contract is not PASS"
    )


# ============================================================
# Deterministic smoke subset: four rows / fold / task
# ============================================================

task_rows = {}

for task in TASKS:

    p = OV / f"datasets/frozen/{task}.jsonl"
    rows = read_jsonl(p)

    selected = []

    by_fold = {
        f: []
        for f in range(5)
    }

    for r in rows:
        by_fold[int(r["fold"])].append(r)

    for fold in range(5):

        xs = by_fold[fold]

        if len(xs) < ROWS_PER_FOLD:
            raise RuntimeError(
                f"{task}: fold {fold} has too few rows"
            )

        # Frozen files already have deterministic ordering.
        selected.extend(
            xs[:ROWS_PER_FOLD]
        )

    if len(selected) != 5 * ROWS_PER_FOLD:
        raise RuntimeError(task)

    folds = Counter(
        int(x["fold"])
        for x in selected
    )

    if set(folds) != set(range(5)):
        raise RuntimeError(
            f"{task}: smoke lost folds"
        )

    task_rows[task] = selected

    print(
        "SMOKE_SUBSET",
        task,
        "rows=",
        len(selected),
        "folds=",
        dict(sorted(folds.items())),
        flush=True,
    )


# ============================================================
# Load frozen quantizer-specific model machinery
# ============================================================

freg = read_json(
    OV
    / "registry/"
      "source_formal_registry_v1.json"
)

model_hits = [
    x
    for x in freg["models"]
    if x["model_tag"] == MODEL_TAG
]

if len(model_hits) != 1:
    raise RuntimeError(
        f"model registry mismatch: {MODEL_TAG}"
    )

model_entry_frozen = model_hits[0]

selected_layers = [
    int(x)
    for x in model_entry_frozen["selected_layers"]
]

if selected_layers != [14, 21, 27]:
    raise RuntimeError(
        f"unexpected layers: {selected_layers}"
    )

qreg = rc.get_quant_registry(
    QUANTIZER
)

condition_hits = [
    x
    for x in freg["conditions"]
    if x["condition_id"] == CONDITION_ID
]

if len(condition_hits) != 1:
    raise RuntimeError(
        "condition missing from frozen registry"
    )

causal, pipe = rc.load_quant_modules(
    QUANTIZER
)

target = rc.get_causal_target(
    qreg,
    CONDITION_ID,
    selected_layers[-1],
)

print(
    "LOADING_MODELS",
    CONDITION_ID,
    flush=True,
)

fp_model, q_model, tok, model_entry, _extra = (
    causal.load_models(
        qreg,
        target,
    )
)

if tok.pad_token_id is None:
    if tok.eos_token_id is None:
        raise RuntimeError(
            "tokenizer has no pad/eos token"
        )
    tok.pad_token = tok.eos_token

pad_id = int(tok.pad_token_id)

fp_model.config.use_cache = False
q_model.config.use_cache = False

layers_fp = pipe.get_transformer_layers(
    fp_model
)
layers_q = pipe.get_transformer_layers(
    q_model
)

if len(layers_fp) != len(layers_q):
    raise RuntimeError(
        "FP/Q layer-count mismatch"
    )

if max(selected_layers) >= len(layers_fp):
    raise RuntimeError(
        "selected layer out of range"
    )


def model_device(model):
    try:
        return pipe.embedding_device(model)
    except Exception:
        for p in model.parameters():
            if p.device.type != "meta":
                return p.device
    raise RuntimeError(
        "could not resolve model device"
    )


fp_device = model_device(fp_model)
q_device = model_device(q_model)

print(
    "DEVICES",
    "FP=",
    fp_device,
    "Q=",
    q_device,
    "GPU=",
    rc.gpu_name(),
    flush=True,
)


# ============================================================
# Frozen token interface validation
# ============================================================

def build_context_tokens(row: dict) -> tuple[list[int], int]:

    info = row["model_tokens"][MODEL_TAG]

    target_pos = int(
        info["target_token_position"]
    )

    expected_target_id = int(
        info["target_token_id"]
    )

    ids = tok(
        row["full_text"],
        add_special_tokens=False,
    ).input_ids

    if target_pos <= 0:
        raise RuntimeError(
            f"invalid target_pos: {row['id']}"
        )

    if target_pos >= len(ids):
        raise RuntimeError(
            f"target pos out of range: {row['id']}"
        )

    got_target_id = int(
        ids[target_pos]
    )

    if got_target_id != expected_target_id:
        raise RuntimeError(
            "frozen target-token drift: "
            f"{row['id']} "
            f"expected={expected_target_id} "
            f"got={got_target_id}"
        )

    expected_context_count = int(
        info["context_token_count"]
    )

    if target_pos != expected_context_count:
        raise RuntimeError(
            "context-token-count drift: "
            f"{row['id']} "
            f"{target_pos} != "
            f"{expected_context_count}"
        )

    context = [
        int(x)
        for x in ids[:target_pos]
    ]

    if not context:
        raise RuntimeError(
            f"empty context: {row['id']}"
        )

    return (
        context,
        expected_target_id,
    )


# ============================================================
# Full-vocabulary forward + hidden capture
# ============================================================

def forward_capture(
    model,
    layers,
    device,
    rows: list[dict],
):
    token_lists = []
    target_ids = []

    for r in rows:
        ids, tid = build_context_tokens(r)
        token_lists.append(ids)
        target_ids.append(tid)

    input_ids, attention_mask, positions = (
        rc.pad_batch(
            token_lists,
            pad_id,
            device,
        )
    )

    batch_idx = torch.arange(
        len(rows),
        device=device,
    )

    captures = {}
    handles = []

    for li in selected_layers:

        def make_hook(layer_index):

            def hook(
                module,
                args,
                kwargs,
            ):
                hidden = (
                    args[0]
                    if args
                    else kwargs["hidden_states"]
                )

                captures[layer_index] = (
                    hidden[
                        batch_idx,
                        positions,
                        :
                    ]
                    .detach()
                    .to(
                        "cpu",
                        dtype=torch.float16,
                    )
                    .contiguous()
                )

            return hook

        handles.append(
            layers[li].register_forward_pre_hook(
                make_hook(li),
                with_kwargs=True,
            )
        )

    try:
        with torch.inference_mode():

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )

            logits = (
                out.logits[
                    batch_idx,
                    positions,
                    :
                ]
                .float()
            )

    finally:
        for h in handles:
            h.remove()

    if set(captures) != set(
        selected_layers
    ):
        raise RuntimeError(
            "hidden capture incomplete: "
            f"{captures.keys()}"
        )

    top2_val, top2_idx = torch.topk(
        logits,
        k=2,
        dim=-1,
    )

    pred = top2_idx[:, 0]

    target_tensor = torch.tensor(
        target_ids,
        dtype=torch.long,
        device=logits.device,
    )

    row_idx = torch.arange(
        logits.shape[0],
        device=logits.device,
    )

    target_logits = logits[
        row_idx,
        target_tensor,
    ]

    lse = torch.logsumexp(
        logits,
        dim=-1,
    )

    target_logprob = (
        target_logits - lse
    )

    probs = torch.softmax(
        logits,
        dim=-1,
    )

    entropy = (
        lse
        - (
            probs * logits
        ).sum(dim=-1)
    )

    margin = (
        top2_val[:, 0]
        - top2_val[:, 1]
    )

    behavior = {
        "pred_token_id":
            pred.detach().cpu(),
        "target_token_id":
            target_tensor.detach().cpu(),
        "target_logprob":
            target_logprob.detach().cpu(),
        "nll":
            (-target_logprob).detach().cpu(),
        "top1_logit":
            top2_val[:, 0].detach().cpu(),
        "top2_logit":
            top2_val[:, 1].detach().cpu(),
        "margin":
            margin.detach().cpu(),
        "entropy":
            entropy.detach().cpu(),
    }

    del probs, logits, out

    return captures, behavior


# ============================================================
# Collect one model side
# ============================================================

def collect_side(
    side_name: str,
    model,
    layers,
    device,
    rows: list[dict],
):

    all_hidden = {
        li: []
        for li in selected_layers
    }

    behaviors = {
        k: []
        for k in [
            "pred_token_id",
            "target_token_id",
            "target_logprob",
            "nll",
            "top1_logit",
            "top2_logit",
            "margin",
            "entropy",
        ]
    }

    for st in range(
        0,
        len(rows),
        BATCH_SIZE,
    ):
        en = min(
            len(rows),
            st + BATCH_SIZE,
        )

        caps, beh = forward_capture(
            model,
            layers,
            device,
            rows[st:en],
        )

        for li in selected_layers:
            all_hidden[li].append(
                caps[li]
            )

        for k in behaviors:
            behaviors[k].append(
                beh[k]
            )

    hidden = {
        li: torch.cat(
            all_hidden[li],
            dim=0,
        ).contiguous()
        for li in selected_layers
    }

    behavior = {
        k: torch.cat(
            v,
            dim=0,
        ).contiguous()
        for k, v in behaviors.items()
    }

    print(
        "COLLECT_SIDE_PASS",
        side_name,
        "rows=",
        len(rows),
        flush=True,
    )

    return hidden, behavior


# ============================================================
# Batch-single semantic audit
# ============================================================

def semantic_audit(
    model,
    layers,
    device,
    rows,
    batched_behavior,
):
    # One example from three folds, deterministic.
    probe_indices = [
        0,
        min(5, len(rows) - 1),
        min(10, len(rows) - 1),
    ]

    max_nll_diff = 0.0
    max_margin_diff = 0.0
    pred_match = True

    for i in probe_indices:

        _h, single = forward_capture(
            model,
            layers,
            device,
            [rows[i]],
        )

        bp = int(
            batched_behavior[
                "pred_token_id"
            ][i]
        )

        sp = int(
            single[
                "pred_token_id"
            ][0]
        )

        pred_match &= (
            bp == sp
        )

        max_nll_diff = max(
            max_nll_diff,
            abs(
                float(
                    batched_behavior[
                        "nll"
                    ][i]
                )
                - float(
                    single["nll"][0]
                )
            ),
        )

        max_margin_diff = max(
            max_margin_diff,
            abs(
                float(
                    batched_behavior[
                        "margin"
                    ][i]
                )
                - float(
                    single["margin"][0]
                )
            ),
        )

    audit = {
        "checked_rows":
            len(probe_indices),
        "pred_match":
            bool(pred_match),
        "max_nll_abs_diff":
            float(max_nll_diff),
        "max_margin_abs_diff":
            float(max_margin_diff),
        "engineering_tolerance":
            0.10,
    }

    if (
        not pred_match
        or max_nll_diff > 0.10
        or max_margin_diff > 0.10
    ):
        raise RuntimeError(
            "batched-vs-single "
            f"semantic mismatch: {audit}"
        )

    return audit


# ============================================================
# Run three tasks
# ============================================================

task_manifest = {}

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

for task in TASKS:

    rows = task_rows[task]

    print(
        "\nTASK_START",
        task,
        flush=True,
    )

    fp_hidden, fp_beh = collect_side(
        "fp",
        fp_model,
        layers_fp,
        fp_device,
        rows,
    )

    q_hidden, q_beh = collect_side(
        "q",
        q_model,
        layers_q,
        q_device,
        rows,
    )

    fp_audit = semantic_audit(
        fp_model,
        layers_fp,
        fp_device,
        rows,
        fp_beh,
    )

    q_audit = semantic_audit(
        q_model,
        layers_q,
        q_device,
        rows,
        q_beh,
    )

    fp_pred = fp_beh[
        "pred_token_id"
    ].numpy()

    q_pred = q_beh[
        "pred_token_id"
    ].numpy()

    flips = (
        fp_pred != q_pred
    )

    n_flips = int(
        flips.sum()
    )

    exact_fp = (
        fp_beh["pred_token_id"]
        == fp_beh["target_token_id"]
    )

    exact_q = (
        q_beh["pred_token_id"]
        == q_beh["target_token_id"]
    )

    row_ids = [
        r["id"]
        for r in rows
    ]

    fold_ids = [
        int(r["fold"])
        for r in rows
    ]

    td = OUT / task
    td.mkdir(
        parents=True,
        exist_ok=True,
    )

    fp_path = td / "fp.pt"
    q_path = td / "q.pt"

    save_torch(
        fp_path,
        {
            "format":
                "open_vocab_v1_collection_smoke_v1",
            "side": "fp",
            "task": task,
            "model_tag": MODEL_TAG,
            "row_ids": row_ids,
            "fold_ids": fold_ids,
            "selected_layers":
                selected_layers,
            "states":
                fp_hidden,
            "behavior":
                fp_beh,
        },
    )

    save_torch(
        q_path,
        {
            "format":
                "open_vocab_v1_collection_smoke_v1",
            "side": "q",
            "task": task,
            "model_tag": MODEL_TAG,
            "condition_id":
                CONDITION_ID,
            "row_ids": row_ids,
            "fold_ids": fold_ids,
            "selected_layers":
                selected_layers,
            "states":
                q_hidden,
            "behavior":
                q_beh,
        },
    )

    task_manifest[task] = {
        "rows": len(rows),
        "fold_counts": dict(
            Counter(fold_ids)
        ),
        "natural_flips":
            n_flips,
        "flip_rate":
            n_flips / len(rows),
        "fp_exact_top1":
            float(
                exact_fp.float().mean()
            ),
        "q_exact_top1":
            float(
                exact_q.float().mean()
            ),
        "fp_mean_nll":
            float(
                fp_beh[
                    "nll"
                ].float().mean()
            ),
        "q_mean_nll":
            float(
                q_beh[
                    "nll"
                ].float().mean()
            ),
        "fp_mean_entropy":
            float(
                fp_beh[
                    "entropy"
                ].float().mean()
            ),
        "q_mean_entropy":
            float(
                q_beh[
                    "entropy"
                ].float().mean()
            ),
        "fp_batch_single":
            fp_audit,
        "q_batch_single":
            q_audit,
        "fp_sha256":
            rc.sha256_file(fp_path),
        "q_sha256":
            rc.sha256_file(q_path),
    }

    print(
        json.dumps(
            {
                "event":
                    "task_complete",
                "task":
                    task,
                **task_manifest[task],
            },
            indent=2,
        ),
        flush=True,
    )


# ============================================================
# Global smoke gate
# ============================================================

total_rows = sum(
    x["rows"]
    for x in task_manifest.values()
)

total_flips = sum(
    x["natural_flips"]
    for x in task_manifest.values()
)

if total_rows != 60:
    raise RuntimeError(
        f"expected 60 smoke rows, got {total_rows}"
    )

if total_flips <= 0:
    raise RuntimeError(
        "No natural FP/Q flip in entire smoke; "
        "likely behavioral interface bug."
    )

for task in TASKS:
    if task_manifest[task][
        "fp_batch_single"
    ]["pred_match"] is not True:
        raise RuntimeError(task)

    if task_manifest[task][
        "q_batch_single"
    ]["pred_match"] is not True:
        raise RuntimeError(task)


manifest = {
    "status": "PASS",
    "stage":
        "open_vocab_v1_O1_collection_smoke",
    "dataset_contract_sha256":
        actual_contract_sha,
    "quantizer":
        QUANTIZER,
    "condition_id":
        CONDITION_ID,
    "model_tag":
        MODEL_TAG,
    "selected_layers":
        selected_layers,
    "rows_per_fold_per_task":
        ROWS_PER_FOLD,
    "total_rows":
        total_rows,
    "total_natural_flips":
        total_flips,
    "tasks":
        task_manifest,
    "gpu":
        rc.gpu_name(),
}

manifest_path = (
    OUT / "manifest.json"
)

save_json(
    manifest_path,
    manifest,
)

print()
print(
    "================================"
    "============================"
)
print(
    "O1_COLLECTION_SMOKE_PASS=true"
)
print(
    "TOTAL_ROWS=",
    total_rows,
)
print(
    "TOTAL_NATURAL_FLIPS=",
    total_flips,
)
for task in TASKS:
    print(
        task,
        "FLIPS=",
        task_manifest[task][
            "natural_flips"
        ],
        "RATE=",
        round(
            task_manifest[task][
                "flip_rate"
            ],
            6,
        ),
    )
print(
    "MANIFEST=",
    manifest_path,
)
print(
    "MANIFEST_SHA256=",
    rc.sha256_file(
        manifest_path
    ),
)
print(
    "================================"
    "============================"
)

del fp_model, q_model
gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()
