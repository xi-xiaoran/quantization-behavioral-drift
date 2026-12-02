#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch


ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
OV = WS / "open_vocab_v1"
SNAP = OV / "src/source_snapshot"

sys.path.insert(0, str(SNAP))
import rc_common as rc  # noqa: E402


TASKS = [
    "lambada",
    "triviaqa",
    "gsm8k",
]

EXPECTED_DATASET_SHA = (
    "660ef18256b5c00563317c9f25a28bc"
    "723b52cb3bfdee18bddd4fa83d7c02735"
)

REGISTRY_PATH = (
    OV
    / "registry/"
      "OPEN_VOCAB_COLLECTION_REGISTRY_v1.json"
)

DATASET_CONTRACT = (
    OV
    / "protocol/"
      "OPEN_VOCAB_DATASET_CONTRACT_v1.json"
)


# ============================================================
# IO
# ============================================================

def load_json(path: Path) -> Any:
    return json.loads(
        path.read_text()
    )


def read_jsonl(path: Path):
    out = []
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            if line.strip():
                out.append(
                    json.loads(line)
                )
    return out


def save_json(path: Path, obj: Any):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    tmp.replace(path)


def save_torch(path: Path, obj: Any):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    tmp = Path(str(path) + ".tmp")
    torch.save(
        obj,
        tmp,
    )
    tmp.replace(path)


# ============================================================
# Arguments / frozen gates
# ============================================================

ap = argparse.ArgumentParser()

ap.add_argument(
    "--target-index",
    type=int,
    required=True,
)

ap.add_argument(
    "--batch-size",
    type=int,
    default=8,
)

args = ap.parse_args()


actual_dataset_sha = rc.sha256_file(
    DATASET_CONTRACT
)

if actual_dataset_sha != EXPECTED_DATASET_SHA:
    raise RuntimeError(
        "dataset contract SHA drift: "
        f"{actual_dataset_sha}"
    )

creg = load_json(
    REGISTRY_PATH
)

if creg["status"] != "FROZEN":
    raise RuntimeError(
        "collection registry not frozen"
    )

targets = creg["targets"]

if not (
    0 <= args.target_index < len(targets)
):
    raise RuntimeError(
        f"invalid target index "
        f"{args.target_index}"
    )

entry = targets[
    args.target_index
]

side = entry["side"]
target_id = entry["target_id"]
model_tag = entry["model_tag"]
quantizer = entry["quantizer"]
condition_id = entry["condition_id"]

selected_layers = [
    int(x)
    for x in entry["selected_layers"]
]

print(
    json.dumps(
        {
            "event": "target_start",
            "index": args.target_index,
            "target_id": target_id,
            "side": side,
            "quantizer": quantizer,
            "model_tag": model_tag,
            "condition_id": condition_id,
            "layers": selected_layers,
            "batch_size":
                args.batch_size,
        },
        indent=2,
    ),
    flush=True,
)


# ============================================================
# Reuse protection
# ============================================================

OUT = (
    OV
    / "collection/formal"
    / target_id
)

manifest_path = (
    OUT / "manifest.json"
)

if manifest_path.is_file():

    old = load_json(
        manifest_path
    )

    if (
        old.get("status") == "PASS"
        and old.get(
            "dataset_contract_sha256"
        ) == actual_dataset_sha
        and old.get("target_id")
        == target_id
    ):
        print(
            "EXISTING_FORMAL_COLLECTION_PASS=true",
            target_id,
            flush=True,
        )
        raise SystemExit(0)

    raise RuntimeError(
        "Existing non-reusable formal "
        f"collection artifact: "
        f"{manifest_path}"
    )


# ============================================================
# Load model
# ============================================================

qreg = rc.get_quant_registry(
    quantizer
)

causal, pipe = rc.load_quant_modules(
    quantizer
)

load_target = rc.get_causal_target(
    qreg,
    condition_id,
    selected_layers[-1],
)

print(
    "LOAD_MODELS",
    target_id,
    flush=True,
)

fp_model, q_model, tok, model_entry, _extra = (
    causal.load_models(
        qreg,
        load_target,
    )
)

if tok.pad_token_id is None:
    if tok.eos_token_id is None:
        raise RuntimeError(
            "tokenizer has no pad/eos"
        )
    tok.pad_token = tok.eos_token

pad_id = int(
    tok.pad_token_id
)


# Keep only the scientific target side in GPU memory.
if side == "fp":
    model = fp_model
    del q_model
else:
    model = q_model
    del fp_model

gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()

model.eval()
model.config.use_cache = False

layers = pipe.get_transformer_layers(
    model
)

if max(selected_layers) >= len(layers):
    raise RuntimeError(
        "selected layer out of range: "
        f"{selected_layers} / "
        f"{len(layers)}"
    )


def model_device(model):

    try:
        return pipe.embedding_device(
            model
        )
    except Exception:
        pass

    for p in model.parameters():
        if p.device.type != "meta":
            return p.device

    raise RuntimeError(
        "cannot determine model device"
    )


device = model_device(
    model
)

print(
    "MODEL_READY",
    target_id,
    "DEVICE=",
    device,
    "GPU=",
    rc.gpu_name(),
    flush=True,
)


# ============================================================
# Frozen row tokenization
# ============================================================

def build_context_tokens(
    row: dict,
):

    if model_tag not in row["model_tokens"]:
        raise RuntimeError(
            f"missing model token spec "
            f"{model_tag}: {row['id']}"
        )

    info = row[
        "model_tokens"
    ][model_tag]

    target_pos = int(
        info[
            "target_token_position"
        ]
    )

    expected_target_id = int(
        info[
            "target_token_id"
        ]
    )

    expected_context_count = int(
        info[
            "context_token_count"
        ]
    )

    ids = tok(
        row["full_text"],
        add_special_tokens=False,
    ).input_ids

    if target_pos <= 0:
        raise RuntimeError(
            f"invalid target position: "
            f"{row['id']}"
        )

    if target_pos >= len(ids):
        raise RuntimeError(
            f"target position OOR: "
            f"{row['id']}"
        )

    if int(
        ids[target_pos]
    ) != expected_target_id:
        raise RuntimeError(
            "target token drift: "
            f"{row['id']} "
            f"{ids[target_pos]} != "
            f"{expected_target_id}"
        )

    if (
        target_pos
        != expected_context_count
    ):
        raise RuntimeError(
            "context length drift: "
            f"{row['id']}"
        )

    context = [
        int(x)
        for x in ids[:target_pos]
    ]

    if not context:
        raise RuntimeError(
            f"empty context: "
            f"{row['id']}"
        )

    return (
        context,
        expected_target_id,
    )


# ============================================================
# Forward
# ============================================================

def forward_capture(
    rows: list[dict],
):

    token_lists = []
    target_ids = []

    for row in rows:

        x, y = build_context_tokens(
            row
        )

        token_lists.append(x)
        target_ids.append(y)

    (
        input_ids,
        attention_mask,
        positions,
    ) = rc.pad_batch(
        token_lists,
        pad_id,
        device,
    )

    bsz = len(rows)

    batch_idx = torch.arange(
        bsz,
        device=device,
    )

    captures = {}
    handles = []

    for layer_index in selected_layers:

        def make_hook(li):

            def hook(
                module,
                hook_args,
                hook_kwargs,
            ):
                hidden = (
                    hook_args[0]
                    if hook_args
                    else hook_kwargs[
                        "hidden_states"
                    ]
                )

                captures[li] = (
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
            layers[
                layer_index
            ].register_forward_pre_hook(
                make_hook(
                    layer_index
                ),
                with_kwargs=True,
            )
        )

    try:

        with torch.inference_mode():

            out = model(
                input_ids=input_ids,
                attention_mask=
                    attention_mask,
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
            "hidden capture incomplete"
        )

    top2_val, top2_idx = (
        torch.topk(
            logits,
            k=2,
            dim=-1,
        )
    )

    pred = top2_idx[:, 0]

    target_tensor = torch.tensor(
        target_ids,
        dtype=torch.long,
        device=logits.device,
    )

    ridx = torch.arange(
        bsz,
        device=logits.device,
    )

    target_logits = logits[
        ridx,
        target_tensor,
    ]

    lse = torch.logsumexp(
        logits,
        dim=-1,
    )

    target_logprob = (
        target_logits
        - lse
    )

    # Exact categorical entropy over the full vocabulary.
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

    behavior = {
        "pred_token_id":
            pred.detach().cpu(),
        "target_token_id":
            target_tensor.detach().cpu(),
        "target_logprob":
            target_logprob.detach().cpu(),
        "nll":
            (-target_logprob)
            .detach().cpu(),
        "top1_logit":
            top2_val[:, 0]
            .detach().cpu(),
        "top2_logit":
            top2_val[:, 1]
            .detach().cpu(),
        "margin":
            (
                top2_val[:, 0]
                - top2_val[:, 1]
            )
            .detach().cpu(),
        "entropy":
            entropy.detach().cpu(),
    }

    del (
        probs,
        logits,
        out,
        input_ids,
        attention_mask,
    )

    return (
        captures,
        behavior,
    )


# ============================================================
# One task
# ============================================================

def collect_task(
    task: str,
    rows: list[dict],
):

    hidden_parts = {
        li: []
        for li in selected_layers
    }

    behavior_parts = {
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

    n = len(rows)
    bs = max(
        1,
        int(args.batch_size),
    )

    for st in range(
        0,
        n,
        bs,
    ):

        en = min(
            n,
            st + bs,
        )

        caps, beh = (
            forward_capture(
                rows[st:en]
            )
        )

        for li in selected_layers:
            hidden_parts[
                li
            ].append(
                caps[li]
            )

        for k in behavior_parts:
            behavior_parts[
                k
            ].append(
                beh[k]
            )

        batch_no = st // bs

        if (
            batch_no % 100 == 0
            or en == n
        ):
            print(
                json.dumps({
                    "event":
                        "collect_progress",
                    "target_id":
                        target_id,
                    "task":
                        task,
                    "completed":
                        en,
                    "total":
                        n,
                }),
                flush=True,
            )

    states = {
        li: torch.cat(
            hidden_parts[li],
            dim=0,
        ).contiguous()
        for li in selected_layers
    }

    behavior = {
        k: torch.cat(
            behavior_parts[k],
            dim=0,
        ).contiguous()
        for k in behavior_parts
    }

    for li in selected_layers:
        if states[li].shape[0] != n:
            raise RuntimeError(
                f"hidden row mismatch "
                f"{task} layer={li}"
            )

    if (
        behavior[
            "pred_token_id"
        ].shape[0]
        != n
    ):
        raise RuntimeError(
            f"behavior row mismatch "
            f"{task}"
        )

    return (
        states,
        behavior,
    )


# ============================================================
# Batch-v-single audit
# ============================================================

def semantic_audit(
    rows,
    batched_behavior,
):

    if len(rows) < 3:
        raise RuntimeError(
            "task too small"
        )

    probe = [
        0,
        len(rows) // 2,
        len(rows) - 1,
    ]

    pred_match = True
    max_nll = 0.0
    max_margin = 0.0

    for i in probe:

        _caps, one = (
            forward_capture(
                [rows[i]]
            )
        )

        pred_match &= (
            int(
                batched_behavior[
                    "pred_token_id"
                ][i]
            )
            ==
            int(
                one[
                    "pred_token_id"
                ][0]
            )
        )

        max_nll = max(
            max_nll,
            abs(
                float(
                    batched_behavior[
                        "nll"
                    ][i]
                )
                -
                float(
                    one["nll"][0]
                )
            ),
        )

        max_margin = max(
            max_margin,
            abs(
                float(
                    batched_behavior[
                        "margin"
                    ][i]
                )
                -
                float(
                    one[
                        "margin"
                    ][0]
                )
            ),
        )

    audit = {
        "checked_rows":
            len(probe),
        "pred_match":
            bool(pred_match),
        "max_nll_abs_diff":
            float(max_nll),
        "max_margin_abs_diff":
            float(max_margin),
        "gate_policy":
            "full_vocab_argmax_identity_required; "
            "NLL_and_margin_drift_recorded_as_diagnostics",
    }

    # Formal collection itself always uses the frozen batch size.
    # The batch-v-single check is an engineering semantic audit.
    # For the behavioral interface used by the causal experiments,
    # exact full-vocabulary argmax identity is the hard invariant.
    # Secondary scalar numerical drift is retained in the manifest
    # rather than thresholded by an arbitrary absolute constant.
    if not pred_match:
        raise RuntimeError(
            "batch-single full-vocabulary "
            f"argmax mismatch: {audit}"
        )

    return audit


# ============================================================
# Run all 3 tasks
# ============================================================

task_manifest = {}

for task in TASKS:

    rows_path = (
        OV
        / "datasets/frozen"
        / f"{task}.jsonl"
    )

    rows = read_jsonl(
        rows_path
    )

    print(
        "TASK_START",
        target_id,
        task,
        "ROWS=",
        len(rows),
        flush=True,
    )

    states, behavior = (
        collect_task(
            task,
            rows,
        )
    )

    audit = semantic_audit(
        rows,
        behavior,
    )

    row_ids = [
        r["id"]
        for r in rows
    ]

    fold_ids = [
        int(r["fold"])
        for r in rows
    ]

    if set(fold_ids) != set(
        range(5)
    ):
        raise RuntimeError(
            f"{task}: fold coverage"
        )

    td = OUT / task

    payload_path = (
        td / "collection.pt"
    )

    payload = {
        "format":
            "open_vocab_v1_formal_collection_v1",
        "protocol_version":
            "open_vocab_v1",
        "dataset_contract_sha256":
            actual_dataset_sha,
        "target_id":
            target_id,
        "side":
            side,
        "model_tag":
            model_tag,
        "quantizer":
            quantizer,
        "condition_id":
            condition_id,
        "task":
            task,
        "row_ids":
            row_ids,
        "fold_ids":
            fold_ids,
        "selected_layers":
            selected_layers,
        "states":
            states,
        "behavior":
            behavior,
    }

    save_torch(
        payload_path,
        payload,
    )

    exact = (
        behavior[
            "pred_token_id"
        ]
        ==
        behavior[
            "target_token_id"
        ]
    )

    task_manifest[task] = {
        "rows":
            len(rows),
        "fold_counts":
            dict(
                sorted(
                    Counter(
                        fold_ids
                    ).items()
                )
            ),
        "exact_top1":
            float(
                exact.float().mean()
            ),
        "mean_nll":
            float(
                behavior[
                    "nll"
                ].float().mean()
            ),
        "mean_entropy":
            float(
                behavior[
                    "entropy"
                ].float().mean()
            ),
        "mean_margin":
            float(
                behavior[
                    "margin"
                ].float().mean()
            ),
        "batch_single_audit":
            audit,
        "collection_path":
            str(payload_path),
        "collection_sha256":
            rc.sha256_file(
                payload_path
            ),
    }

    print(
        json.dumps(
            {
                "event":
                    "task_complete",
                "target_id":
                    target_id,
                "task":
                    task,
                **task_manifest[task],
            },
            indent=2,
        ),
        flush=True,
    )

    del (
        payload,
        states,
        behavior,
        rows,
    )

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# Final manifest
# ============================================================

expected_rows = {
    "lambada": 5153,
    "triviaqa": 5000,
    "gsm8k": 5264,
}

for task, n in expected_rows.items():

    if (
        task_manifest[
            task
        ]["rows"]
        != n
    ):
        raise RuntimeError(
            f"{task} row count drift"
        )


manifest = {
    "status": "PASS",
    "stage":
        "open_vocab_v1_O1_formal_collection",
    "protocol_version":
        "open_vocab_v1",
    "dataset_contract_sha256":
        actual_dataset_sha,
    "collection_registry_sha256":
        rc.sha256_file(
            REGISTRY_PATH
        ),
    "target_index":
        int(args.target_index),
    "target_id":
        target_id,
    "side":
        side,
    "model_tag":
        model_tag,
    "quantizer":
        quantizer,
    "condition_id":
        condition_id,
    "selected_layers":
        selected_layers,
    "batch_size":
        int(args.batch_size),
    "gpu":
        rc.gpu_name(),
    "slurm_job_id":
        os.environ.get(
            "SLURM_JOB_ID"
        ),
    "slurm_array_task_id":
        os.environ.get(
            "SLURM_ARRAY_TASK_ID"
        ),
    "tasks":
        task_manifest,
}

save_json(
    manifest_path,
    manifest,
)

print()
print(
    "O1_FORMAL_COLLECTION_PASS=true",
    target_id,
    flush=True,
)
print(
    "MANIFEST=",
    manifest_path,
    flush=True,
)
print(
    "MANIFEST_SHA256=",
    rc.sha256_file(
        manifest_path
    ),
    flush=True,
)

del model
gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()
