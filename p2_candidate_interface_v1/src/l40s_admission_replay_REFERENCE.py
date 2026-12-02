#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
OV = WS / "open_vocab_v1"
MECH = OV / "mechanism_v1"

sys.path.insert(0, str(MECH / "src"))
from ov_common import (  # noqa: E402
    TASKS,
    aligned_folds,
    collection_target,
    get_causal_target,
    get_quant_registry,
    load_collection,
    load_quant_modules,
    load_token_cache,
    mechanism_contract,
    mechanism_registry,
    pad_batch,
    stratified_limit_indices,
)

ap = argparse.ArgumentParser()
ap.add_argument("--cell-index", type=int, required=True)
ap.add_argument("--side", choices=["fp", "q"], required=True)
ap.add_argument("--load-quantizer", choices=["gptq", "awq", "rtn"], required=True)
args = ap.parse_args()

reg = mechanism_registry()
contract = mechanism_contract()
cell = reg["cells"][args.cell_index]

model_tag = cell["model_tag"]
model_meta = next(x for x in reg["models"] if x["model_tag"] == model_tag)
selected_layers = [int(x) for x in model_meta["selected_layers"]]

if args.side == "q":
    if args.load_quantizer != cell["quantizer"]:
        raise RuntimeError("Q replay must use original Q quantizer runtime")
    condition_id = cell["condition_id"]
    expected_target = cell["q_target_id"]
else:
    # This is EXACTLY how the unique FP O1 collection for every model was loaded:
    # GPTQ environment, model-specific GPTQ-C4 load anchor, retain FP side.
    if args.load_quantizer != "gptq":
        raise RuntimeError("FP forensic replay must use GPTQ O1 runtime")
    condition_id = model_meta["gptq_anchor_condition_id"]
    expected_target = cell["fp_target_id"]

print(
    "FORENSIC_START",
    "cell=", args.cell_index,
    "side=", args.side,
    "model=", model_tag,
    "load_quantizer=", args.load_quantizer,
    "condition=", condition_id,
    "expected_target=", expected_target,
    flush=True,
)

qreg = get_quant_registry(args.load_quantizer)
causal, pipe = load_quant_modules(args.load_quantizer)

# Any selected layer resolves the same condition/model load target.
target = get_causal_target(qreg, condition_id, selected_layers[-1])

fp, q, tok, _m, _c = causal.load_models(qreg, target)

if tok.pad_token_id is None:
    if tok.eos_token_id is None:
        raise RuntimeError("no pad/eos")
    tok.pad_token = tok.eos_token
pad_id = int(tok.pad_token_id)

if args.side == "fp":
    model = fp
    del q
else:
    model = q
    del fp

gc.collect()
torch.cuda.empty_cache()

model.eval()
model.config.use_cache = False
layers = pipe.get_transformer_layers(model)
device = pipe.embedding_device(model)


def predict_batch(token_lists, mode: str):
    ids, mask, pos = pad_batch(token_lists, pad_id, device)
    b = len(token_lists)
    bi = torch.arange(b, device=device)

    handles = []
    captures = {}

    if mode == "o1_capture":
        # Reproduce O1 forward_capture() hooks, including the actual CPU fp16
        # capture operation.  They do not alter hidden states.
        for li in selected_layers:
            def make_hook(layer_index):
                def hook(_module, hook_args, hook_kwargs):
                    hidden = (
                        hook_args[0]
                        if hook_args
                        else hook_kwargs["hidden_states"]
                    )
                    captures[layer_index] = (
                        hidden[bi, pos, :]
                        .detach()
                        .to("cpu", dtype=torch.float16)
                        .contiguous()
                    )
                    return None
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
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )
            logits = out.logits[bi, pos, :].float()
            pred = torch.argmax(logits, dim=-1).detach().cpu().numpy().astype(np.int64)
    finally:
        for h in handles:
            h.remove()

    if mode == "o1_capture" and set(captures) != set(selected_layers):
        raise RuntimeError(
            f"incomplete observer captures: {sorted(captures)} vs {selected_layers}"
        )

    return pred


for task in TASKS:
    fc = load_collection(cell["fp_target_id"], task)
    qc = load_collection(cell["q_target_id"], task)

    if fc["row_ids"] != qc["row_ids"]:
        raise RuntimeError(f"row mismatch {task}")

    expected_collection = load_collection(expected_target, task)
    expected = (
        expected_collection["behavior"]["pred_token_id"]
        .numpy()
        .astype(np.int64)
    )

    folds = aligned_folds(task, fc["row_ids"])
    fp_pred = fc["behavior"]["pred_token_id"].numpy().astype(np.int64)
    q_pred = qc["behavior"]["pred_token_id"].numpy().astype(np.int64)

    flip_all = np.nonzero(fp_pred != q_pred)[0].astype(np.int64)
    stable_all = np.nonzero(fp_pred == q_pred)[0].astype(np.int64)

    mf = int(contract["smoke"]["causal_max_flips_per_task"])
    ms = int(contract["smoke"]["causal_max_stable_per_task"])

    flip_idx = stratified_limit_indices(flip_all, folds, mf)
    stable_idx = stratified_limit_indices(stable_all, folds, ms)

    main_idx = np.asarray(
        sorted(set(flip_idx.tolist() + stable_idx.tolist())),
        dtype=np.int64,
    )

    tc = load_token_cache(model_tag, task)
    if tc["row_ids"] != fc["row_ids"]:
        raise RuntimeError(f"token-cache mismatch {task}")
    toks = tc["token_lists"]

    selected = set(int(x) for x in main_idx)
    starts = sorted(set((int(i) // 8) * 8 for i in main_idx))

    results = {}

    for mode in ("plain", "o1_capture"):
        bad = []
        checked = 0

        for start in starts:
            stop = min(len(toks), start + 8)
            full_idx = list(range(start, stop))

            got = predict_batch(
                [toks[i] for i in full_idx],
                mode,
            )

            for local, gi in enumerate(full_idx):
                if gi not in selected:
                    continue
                checked += 1
                if int(got[local]) != int(expected[gi]):
                    bad.append({
                        "global_index": int(gi),
                        "row_id": fc["row_ids"][gi],
                        "expected": int(expected[gi]),
                        "got": int(got[local]),
                    })

        results[mode] = {
            "checked": checked,
            "bad": len(bad),
            "examples": bad[:5],
        }

    print(
        "FORENSIC_RESULT",
        json.dumps(
            {
                "cell_index": args.cell_index,
                "side": args.side,
                "model_tag": model_tag,
                "task": task,
                "load_quantizer": args.load_quantizer,
                "plain_bad": results["plain"]["bad"],
                "o1_capture_bad": results["o1_capture"]["bad"],
                "checked": results["o1_capture"]["checked"],
                "plain_examples": results["plain"]["examples"],
                "capture_examples": results["o1_capture"]["examples"],
            },
            sort_keys=True,
        ),
        flush=True,
    )

del model
gc.collect()
torch.cuda.empty_cache()

print(
    "FORENSIC_WORKER_PASS=true",
    args.cell_index,
    args.side,
    flush=True,
)
