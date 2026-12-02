#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import torch

from rc_common import (
    RC, formal_registry, get_quant_registry, get_causal_target,
    load_quant_modules, load_json, read_jsonl, save_json, save_torch,
    sha256_file, stable_fold, pad_batch, gpu_name,
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-index", type=int, required=True)
    ap.add_argument("--row-batch", type=int, default=4)
    args = ap.parse_args()

    freg = formal_registry()
    target_meta = freg["C_collection_targets"][args.target_index]
    side = target_meta["side"]
    quantizer = target_meta["quantizer"]
    target_id = target_meta["target_id"]
    model_tag = target_meta["model_tag"]
    condition_id = target_meta["condition_id"]
    layers = [int(x) for x in target_meta["selected_layers"]]

    outroot = RC / "C_full_vocab/collection" / target_id
    manifest_path = outroot / "manifest.json"
    if manifest_path.is_file() and load_json(manifest_path).get("status") == "PASS":
        print("C_COLLECTION_REUSE_PASS=true", target_id)
        return

    dataset_manifest = load_json(RC / "C_full_vocab/dataset/MANIFEST.json")
    if dataset_manifest.get("status") != "PASS":
        raise RuntimeError("C dataset manifest not PASS")
    rows = read_jsonl(RC / "C_full_vocab/dataset/frozen_eval_rows.jsonl")

    reg = get_quant_registry(quantizer)
    causal, pipe = load_quant_modules(quantizer)
    load_target = get_causal_target(reg, condition_id, layers[-1])
    fp, q, tok, model_entry, _ = causal.load_models(reg, load_target)

    if side == "fp":
        model = fp
        del q
    else:
        model = q
        del fp
    gc.collect()
    torch.cuda.empty_cache()

    pad_id = int(tok.pad_token_id)
    device = torch.device("cuda:0")
    n = len(rows)
    d = int(model.config.hidden_size)
    states = {layer: torch.empty((n, d), dtype=torch.float16) for layer in layers}
    preds = torch.empty((n,), dtype=torch.int32)
    fold_ids = [stable_fold(r["id"]) for r in rows]
    row_ids = [r["id"] for r in rows]

    try:
        with torch.inference_mode():
            for st in range(0, n, args.row_batch):
                en = min(n, st + args.row_batch)
                token_lists = [
                    tok(r["context"], add_special_tokens=False).input_ids
                    for r in rows[st:en]
                ]
                if any(len(x) < 1 for x in token_lists):
                    raise RuntimeError(f"empty tokenized context in rows {st}:{en}")
                ids, mask, pos = pad_batch(token_lists, pad_id, device)
                ar = torch.arange(en - st, device=device)
                captures = {}
                handles = []
                for layer in layers:
                    block = pipe.get_transformer_layers(model)[layer]
                    def make_hook(layer_id):
                        def hook(module, hook_args):
                            x = hook_args[0]
                            captures[layer_id] = x[ar, pos].detach().cpu().to(torch.float16).contiguous()
                        return hook
                    handles.append(block.register_forward_pre_hook(make_hook(layer)))
                try:
                    out = model(
                        input_ids=ids,
                        attention_mask=mask,
                        use_cache=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                    logits = out.logits[ar, pos]
                    pr = torch.argmax(logits, dim=-1).detach().cpu().to(torch.int32)
                    preds[st:en] = pr
                    for layer in layers:
                        states[layer][st:en] = captures[layer]
                finally:
                    for h in handles:
                        h.remove()
                if st % max(256, args.row_batch) == 0 or en == n:
                    print(json.dumps({
                        "event": "C_collection",
                        "target": target_id,
                        "completed": en,
                        "total": n,
                    }), flush=True)
                del ids, mask, pos, out, logits
                torch.cuda.empty_cache()
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "format": "reviewer_controls_C_full_vocab_collection_v1",
        "target_id": target_id,
        "side": side,
        "quantizer": quantizer,
        "condition_id": None if side == "fp" else condition_id,
        "model_tag": model_tag,
        "row_ids": row_ids,
        "fold_ids": fold_ids,
        "layers": layers,
        "states": states,
        "top1_token": preds,
        "dataset_raw_sha256": dataset_manifest["raw_sha256"],
        "decision_space": "entire_model_vocabulary",
    }
    p = outroot / "collection.pt"
    save_torch(p, payload)
    manifest = {
        "status": "PASS",
        "artifact_type": "C_full_vocab_collection",
        "target_id": target_id,
        "side": side,
        "quantizer": quantizer,
        "condition_id": None if side == "fp" else condition_id,
        "model_tag": model_tag,
        "rows": n,
        "layers": layers,
        "collection_path": str(p),
        "collection_sha256": sha256_file(p),
        "dataset_raw_sha256": dataset_manifest["raw_sha256"],
        "gpu": gpu_name(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    save_json(manifest_path, manifest)
    print("C_COLLECTION_FORMAL_PASS=true", target_id)

if __name__ == "__main__":
    main()
