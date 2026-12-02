#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import torch

from rc_common import (
    RC, WS, SEED, TASKS, formal_registry, get_quant_registry,
    get_model_entry, get_causal_target, load_quant_modules, load_json,
    read_jsonl, save_json, save_torch, sha256_file, pad_batch, gpu_name,
)

def build_prompts(pipe, reg, scoring, task_entry):
    rows = read_jsonl(Path(task_entry["data_path"]))
    return rows, [pipe.build_prompt(r, scoring) for r in rows]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-index", type=int, required=True)
    ap.add_argument("--row-batch", type=int, default=4)
    args = ap.parse_args()

    freg = formal_registry()
    mmeta = freg["models"][args.model_index]
    model_tag = mmeta["model_tag"]
    layers = [int(x) for x in mmeta["selected_layers"]]

    outroot = RC / "A_readout_geometry/intermediate/jacobian_cache" / model_tag
    manifest_path = outroot / "manifest.json"
    if manifest_path.is_file():
        old = load_json(manifest_path)
        if old.get("status") == "PASS":
            print("A_JACOBIAN_REUSE_PASS=true", model_tag)
            return

    # Use the frozen GPTQ runtime only as an exact FP loader/tokenizer reference.
    qname = "gptq"
    reg = get_quant_registry(qname)
    causal, pipe = load_quant_modules(qname)
    rep_cond = next(
        c for c in freg["conditions"]
        if c["quantizer"] == "gptq" and c["model_tag"] == model_tag
    )
    target = get_causal_target(reg, rep_cond["condition_id"], layers[-1])
    fp, q, tok, model_entry, _ = causal.load_models(reg, target)
    del q
    gc.collect()
    torch.cuda.empty_cache()

    label_ids = causal.validate_label_ids(tok, model_entry)
    pad_id = int(tok.pad_token_id)
    scoring = load_json(WS / "protocol/evaluation_scoring_v1.json")
    device = torch.device("cuda:0")

    task_manifests = {}
    try:
        for task_entry in reg["tasks"]:
            task = task_entry["task"]
            rows, prompts = build_prompts(pipe, reg, scoring, task_entry)
            token_lists = [tok(p, add_special_tokens=False).input_ids for p in prompts]
            option_counts = [len(r["options"]) for r in rows]
            n = len(rows)
            d = int(fp.config.hidden_size)
            max_rank = max(option_counts) - 1
            if max_rank < 1:
                raise RuntimeError(
                    f"invalid candidate count in task {task}: "
                    f"max_rank={max_rank}"
                )

            # Storage padding is not basis padding: rank tensor records the exact local rank.
            bases = {
                layer: torch.zeros((n, max_rank, d), dtype=torch.float16)
                for layer in layers
            }
            # Actual numerical rank is example- and layer-specific.
            # It is allowed to be smaller than K-1.
            ranks = {
                layer: torch.zeros(n, dtype=torch.int8)
                for layer in layers
            }
            row_ids = [r["id"] for r in rows]

            # Group by option count so candidate differences are homogeneous within a batch.
            groups = {}
            for i, k in enumerate(option_counts):
                groups.setdefault(int(k), []).append(i)

            completed = 0
            for nopt, indices in sorted(groups.items()):
                for st in range(0, len(indices), args.row_batch):
                    idx = indices[st:st + args.row_batch]
                    toks = [token_lists[i] for i in idx]
                    input_ids, attention_mask, positions = pad_batch(toks, pad_id, device)
                    captures = {}
                    handles = []

                    for li, layer in enumerate(layers):
                        block = pipe.get_transformer_layers(fp)[layer]
                        if li == 0:
                            def make_first_hook(layer_id):
                                def hook(module, hook_args):
                                    x = hook_args[0].detach().requires_grad_(True)
                                    captures[layer_id] = x
                                    return (x,) + tuple(hook_args[1:])
                                return hook
                            h = block.register_forward_pre_hook(make_first_hook(layer))
                        else:
                            def make_hook(layer_id):
                                def hook(module, hook_args):
                                    captures[layer_id] = hook_args[0]
                                return hook
                            h = block.register_forward_pre_hook(make_hook(layer))
                        handles.append(h)

                    try:
                        with torch.enable_grad():
                            out = fp(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                use_cache=False,
                                output_hidden_states=False,
                                return_dict=True,
                            )
                            ar = torch.arange(len(idx), device=device)
                            logits = out.logits[ar, positions]
                            ref = int(label_ids[0])

                            grads_by_layer = {layer: [] for layer in layers}
                            xs = [captures[layer] for layer in layers]
                            for j in range(1, nopt):
                                cid = int(label_ids[j])
                                scalar = (logits[:, cid] - logits[:, ref]).sum()
                                gs = torch.autograd.grad(
                                    scalar, xs,
                                    retain_graph=(j != nopt - 1),
                                    create_graph=False,
                                    allow_unused=False,
                                )
                                for layer, g in zip(layers, gs):
                                    gg = g[ar, positions].float()  # [B,d]
                                    grads_by_layer[layer].append(gg)

                            for layer in layers:
                                G = torch.stack(
                                    grads_by_layer[layer],
                                    dim=-1,
                                )  # [B,d,K-1]

                                # Match the smoke definition exactly:
                                # retain an orthonormal basis for the actual
                                # candidate-logit-difference gradient span.
                                U, S, _ = torch.linalg.svd(
                                    G,
                                    full_matrices=False,
                                )

                                eps = torch.finfo(torch.float32).eps

                                thresholds = torch.maximum(
                                    torch.full_like(S[:, 0], 1e-7),
                                    S[:, 0]
                                    * float(max(G.shape[1], G.shape[2]))
                                    * eps,
                                )

                                for bi, row_i in enumerate(idx):
                                    r_actual = int(
                                        (
                                            S[bi] > thresholds[bi]
                                        ).sum().item()
                                    )

                                    ranks[layer][row_i] = r_actual

                                    if r_actual > 0:
                                        B_local = (
                                            U[bi, :, :r_actual]
                                            .T
                                            .detach()
                                            .cpu()
                                            .to(torch.float16)
                                        )  # [r_actual,d]

                                        bases[layer][
                                            row_i,
                                            :r_actual
                                        ] = B_local
                    finally:
                        for h in handles:
                            h.remove()

                    completed += len(idx)
                    if completed % max(1000, args.row_batch) < args.row_batch or completed == n:
                        print(json.dumps({
                            "event": "A_jacobian",
                            "model": model_tag,
                            "task": task,
                            "completed": completed,
                            "total": n
                        }), flush=True)
                    del input_ids, attention_mask, positions
                    torch.cuda.empty_cache()

            payload = {
                "format": "reviewer_controls_A_local_readout_basis_v1",
                "model_tag": model_tag,
                "task": task,
                "row_ids": row_ids,
                "option_counts": option_counts,
                "local_ranks": ranks,
                "rank_definition": (
                    "per-layer numerical rank of the "
                    "candidate-logit-difference gradient span; "
                    "threshold=max(1e-7, "
                    "s0*max(d,K-1)*eps_float32)"
                ),
                "layers": layers,
                "basis_storage_max_rank": max_rank,
                "basis": bases,
                "definition": "orthonormal basis of gradients of candidate-logit differences wrt selected residual-stream state",
            }
            p = outroot / task / "jacobian.pt"
            save_torch(p, payload)
            task_manifests[task] = {
                "rows": n,
                "path": str(p),
                "sha256": sha256_file(p),
                "max_rank": max_rank,
            }
            del bases, payload
            gc.collect()

    finally:
        del fp
        gc.collect()
        torch.cuda.empty_cache()

    manifest = {
        "status": "PASS",
        "artifact_type": "A_jacobian_cache",
        "model_tag": model_tag,
        "layers": layers,
        "tasks": task_manifests,
        "row_batch": args.row_batch,
        "seed": SEED,
        "gpu": gpu_name(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    save_json(manifest_path, manifest)
    print("A_JACOBIAN_FORMAL_PASS=true", model_tag)

if __name__ == "__main__":
    main()
