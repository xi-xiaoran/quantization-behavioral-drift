#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
RC = WS / "reviewer_controls_v1"

sys.path.insert(0, str(WS / "src"))

from cfv1_pipeline_common import (
    get_transformer_layers,
    load_json,
    match_norm,
    projection,
    random_rotation,
)
from cfv1_causal import (
    load_models,
)

DATA_DIR = RC / "C_full_vocab/dataset"

RAW_EXPECTED_SHA = (
    "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"
)

MODEL_TAG = "qwen25_7b_instruct"
CONDITION_ID = "gptq-w4a16-g128__qwen25_7b_instruct__calib-c4_v1"
LAYER = 27

N_SMOKE = 128
PREFIX_RANK = 8

OUT = (
    RC
    / "C_full_vocab/results/summary/"
    / "c_full_vocab_smoke.json"
)


def sha256(path: Path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)

    return h.hexdigest()


def freeze_lambada():
    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    frozen = DATA_DIR / "frozen_eval_rows.jsonl"
    manifest = DATA_DIR / "MANIFEST.json"

    if frozen.is_file() and manifest.is_file():
        m = json.loads(
            manifest.read_text()
        )

        if (
            m.get("status") == "PASS"
            and m.get("raw_sha256") == RAW_EXPECTED_SHA
        ):
            return frozen, m

        raise RuntimeError(
            "Existing LAMBADA freeze has incompatible identity"
        )

    raw = Path(
        hf_hub_download(
            repo_id="EleutherAI/lambada_openai",
            repo_type="dataset",
            filename="data/lambada_test.jsonl",
        )
    )

    raw_sha = sha256(raw)

    if raw_sha != RAW_EXPECTED_SHA:
        raise RuntimeError(
            f"LAMBADA SHA mismatch: "
            f"{raw_sha} != {RAW_EXPECTED_SHA}"
        )

    rows = []

    regex = re.compile(
        r"^(.*\S)\s+(\S+)\s*$",
        flags=re.DOTALL,
    )

    with raw.open(
        "r",
        encoding="utf-8",
    ) as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            text = str(obj["text"])

            m = regex.match(text)

            if m is None:
                raise RuntimeError(
                    f"cannot split LAMBADA row {i}"
                )

            context = m.group(1)
            heldout_word = m.group(2)

            rows.append({
                "id": f"lambada_openai_test_{i:05d}",
                "context": context,
                "heldout_word": heldout_word,
            })

    with frozen.open(
        "w",
        encoding="utf-8",
    ) as f:
        for r in rows:
            f.write(
                json.dumps(
                    r,
                    ensure_ascii=False,
                )
                + "\n"
            )

    payload = {
        "status": "PASS",
        "dataset_id": "EleutherAI/lambada_openai",
        "source_file": "data/lambada_test.jsonl",
        "split": "test",
        "raw_sha256": raw_sha,
        "n_rows": len(rows),
        "context_rule":
            "remove final whitespace-delimited word; "
            "predict next token over full model vocabulary",
        "chat_template": False,
        "add_special_tokens": False,
    }

    manifest.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    return frozen, payload


def read_jsonl(path: Path):
    out = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            out.append(json.loads(line))

    return out


def capture_one(
    model,
    token_ids: list[int],
    layer: int,
):
    layers = get_transformer_layers(model)

    ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=torch.device("cuda:0"),
    )

    mask = torch.ones_like(ids)
    holder = {}

    def pre_hook(module, args):
        x = args[0]
        holder["state"] = (
            x[0, -1]
            .detach()
            .float()
            .cpu()
            .contiguous()
        )

    handle = layers[layer].register_forward_pre_hook(
        pre_hook
    )

    try:
        with torch.inference_mode():
            out = model(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                return_dict=True,
            )

            logits = out.logits[0, -1].float()
            pred = int(
                torch.argmax(logits).item()
            )
    finally:
        handle.remove()

    return holder["state"], pred


def full_vocab_patch_predict(
    model,
    token_ids: list[int],
    layer: int,
    patches: torch.Tensor,
):
    # patches: [M,d], CPU float32
    layers = get_transformer_layers(model)

    M = int(patches.shape[0])

    ids = torch.tensor(
        token_ids,
        dtype=torch.long,
        device=torch.device("cuda:0"),
    ).unsqueeze(0).repeat(M, 1)

    mask = torch.ones_like(ids)

    def pre_hook(module, args):
        x = args[0].clone()

        x[:, -1, :] = (
            x[:, -1, :]
            + patches.to(
                device=x.device,
                dtype=x.dtype,
            )
        )

        return (x,) + tuple(args[1:])

    handle = layers[layer].register_forward_pre_hook(
        pre_hook
    )

    try:
        with torch.inference_mode():
            out = model(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                return_dict=True,
            )

            pred = torch.argmax(
                out.logits[:, -1, :],
                dim=-1,
            )
    finally:
        handle.remove()

    return [
        int(x)
        for x in pred.detach().cpu().tolist()
    ]


def main():
    frozen, dataset_manifest = freeze_lambada()

    rows = read_jsonl(frozen)[:N_SMOKE]

    reg = load_json(
        WS / "registry/phase1_mechanism_pipeline_registry_v1.json"
    )

    target = next(
        x for x in reg["causal_targets"]
        if x["condition_id"] == CONDITION_ID
        and int(x["layer"]) == LAYER
    )

    fp, q, tok, _, _ = load_models(
        reg,
        target,
    )

    fp_states = []
    q_states = []
    fp_pred = []
    q_pred = []
    token_lists = []

    try:
        for i, row in enumerate(rows):
            ids = tok(
                row["context"],
                add_special_tokens=False,
            ).input_ids

            if len(ids) < 2:
                raise RuntimeError(
                    f"context too short: {row['id']}"
                )

            token_lists.append(ids)

            fs, fp1 = capture_one(
                fp,
                ids,
                LAYER,
            )

            qs, q1 = capture_one(
                q,
                ids,
                LAYER,
            )

            fp_states.append(fs)
            q_states.append(qs)
            fp_pred.append(fp1)
            q_pred.append(q1)

            if (i + 1) % 16 == 0:
                print(
                    json.dumps({
                        "event":
                            "C_full_vocab_collection_smoke",
                        "completed":
                            i + 1,
                        "total":
                            len(rows),
                    }),
                    flush=True,
                )

        FP = torch.stack(
            fp_states,
            dim=0,
        ).float()

        Q = torch.stack(
            q_states,
            dim=0,
        ).float()

        centered = FP - FP.mean(
            0,
            keepdim=True,
        )

        _, _, vh = torch.linalg.svd(
            centered.to("cuda"),
            full_matrices=False,
        )

        max_basis = min(
            32,
            int(vh.shape[0]),
        )

        B = (
            vh[:max_basis]
            .T
            .float()
            .cpu()
            .contiguous()
        )

        if B.shape[1] < PREFIX_RANK:
            raise RuntimeError(
                f"PCA basis rank < {PREFIX_RANK}"
            )

        flips = [
            i
            for i, (a, b)
            in enumerate(zip(fp_pred, q_pred))
            if a != b
        ]

        if len(flips) == 0:
            raise RuntimeError(
                "No full-vocabulary natural flips "
                f"in first {N_SMOKE} LAMBADA rows"
            )

        rotation = random_rotation(
            int(B.shape[1]),
            4242 + LAYER,
        )

        records = []

        for idx in flips:
            delta = FP[idx] - Q[idx]

            core = projection(
                delta,
                B[:, :PREFIX_RANK],
            )

            random_subspace = (
                B
                @ rotation[:, :PREFIX_RANK]
            )

            random_patch = match_norm(
                projection(
                    delta,
                    random_subspace,
                ),
                float(core.norm()),
            )

            patches = torch.stack(
                [
                    core,
                    random_patch,
                    delta,
                ],
                dim=0,
            )

            qout = full_vocab_patch_predict(
                q,
                token_lists[idx],
                LAYER,
                patches,
            )

            fout = full_vocab_patch_predict(
                fp,
                token_lists[idx],
                LAYER,
                -patches,
            )

            records.append({
                "row_id": rows[idx]["id"],
                "fp_top1_token": int(fp_pred[idx]),
                "q_top1_token": int(q_pred[idx]),
                "methods": [
                    f"fp_pca_prefix_r{PREFIX_RANK}",
                    f"random_within_fp_pca_r{PREFIX_RANK}",
                    "full_residual",
                ],
                "q_patched_top1": qout,
                "fp_patched_top1": fout,
                "delta_norm":
                    float(delta.norm()),
                "prefix_norm":
                    float(core.norm()),
            })

        def q_rate(method_index):
            return float(
                np.mean([
                    int(
                        r["q_patched_top1"][method_index]
                        == r["fp_top1_token"]
                    )
                    for r in records
                ])
            )

        def joint_rate(method_index):
            return float(
                np.mean([
                    int(
                        r["q_patched_top1"][method_index]
                        == r["fp_top1_token"]
                        and
                        r["fp_patched_top1"][method_index]
                        == r["q_top1_token"]
                    )
                    for r in records
                ])
            )

        summary = {
            "status": "PASS",
            "artifact_type": "C_full_vocab_smoke",
            "scientific_status":
                "SMOKE_NOT_FORMAL_NONCROSSFIT",
            "dataset": dataset_manifest,
            "model_tag": MODEL_TAG,
            "condition_id": CONDITION_ID,
            "layer": LAYER,
            "n_rows": len(rows),
            "n_natural_flips": len(flips),
            "vocab_size":
                int(fp.config.vocab_size),
            "temporary_smoke_basis":
                "non-cross-fitted FP activation PCA; "
                "formal C will use frozen 5-fold cross-fitting",
            "temporary_smoke_basis_rank":
                int(B.shape[1]),
            "prefix_rank":
                PREFIX_RANK,
            "rates": {
                "prefix_q_rescue":
                    q_rate(0),
                "random_q_rescue":
                    q_rate(1),
                "full_residual_q_rescue":
                    q_rate(2),
                "prefix_joint":
                    joint_rate(0),
                "random_joint":
                    joint_rate(1),
                "full_residual_joint":
                    joint_rate(2),
            },
            "rows": records,
        }

    finally:
        del q
        del fp
        torch.cuda.empty_cache()

    OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUT.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("C_FULL_VOCAB_SMOKE_PASS=true")
    print(
        f"rows={summary['n_rows']} "
        f"flips={summary['n_natural_flips']}"
    )
    print(f"output={OUT}")


if __name__ == "__main__":
    main()
