#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cfv1_pipeline_common import (
    LABELS, TASKS, atomic_json, atomic_jsonl, atomic_torch_save, build_prompt,
    candidate_readout_single, embedding_device, free_model, get_transformer_layers,
    load_json, read_jsonl, sha256_file,
)


def source_sha() -> str:
    return sha256_file(Path(__file__).resolve())


def load_target(reg: dict[str, Any], target_id: str | None, target_map: str | None, target_index: int | None) -> dict[str, Any]:
    if target_id is not None:
        hits = [x for x in reg["collection_targets"] if x["target_id"] == target_id]
        if len(hits) != 1:
            raise RuntimeError(f"collection target not unique: {target_id}")
        return hits[0]
    if target_map is None or target_index is None:
        raise RuntimeError("need --target-id or --target-map + --target-index")
    mapping = load_json(Path(target_map))
    tid = mapping["targets"][int(target_index)]
    return load_target(reg, tid, None, None)


def load_model_and_tokenizer(reg: dict[str, Any], target: dict[str, Any]):
    m = next(x for x in reg["models"] if x["model_tag"] == target["model_tag"])
    tok = AutoTokenizer.from_pretrained(m["fp_snapshot"], local_files_only=True, trust_remote_code=True, use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        if tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token
        else:
            raise RuntimeError(f"{m['model_tag']}: tokenizer has no pad/eos token")
    if target["side"] == "fp":
        model = AutoModelForCausalLM.from_pretrained(
            m["fp_snapshot"], local_files_only=True, trust_remote_code=True,
            torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True,
        )
    else:
        from awq_deterministic_runtime import configure_autoawq_deterministic_gemm
        awq_runtime = configure_autoawq_deterministic_gemm()
        from awq import AutoAWQForCausalLM
        c = next(x for x in reg["conditions"] if x["condition_id"] == target["condition_id"])
        if str(c.get("quantizer", "")).lower() != "awq":
            raise RuntimeError(f"AWQ worker received non-AWQ condition: {c.get('quantizer')}")
        wrapper = AutoAWQForCausalLM.from_quantized(
            c["checkpoint_dir"],
            trust_remote_code=True,
            fuse_layers=False,
            use_exllama=False,
            use_exllama_v2=False,
            batch_size=1,
            safetensors=True,
            device_map={"": 0},
        )
        model = wrapper.model
    model.eval()
    try:
        model.config.use_cache = False
    except Exception:
        pass
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, m


def validate_label_tokens(tok, label_manifest: dict[str, Any]) -> list[int]:
    ids = []
    for label in LABELS:
        got = tok(" " + label, add_special_tokens=False).input_ids
        if len(got) != 1:
            raise RuntimeError(f"label {label}: not one token: {got}")
        expected = int(label_manifest["label_tokens"][label])
        if int(got[0]) != expected:
            raise RuntimeError(f"label token drift {label}: {got[0]} != {expected}")
        ids.append(expected)
    return ids


def forward_batch_capture(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, lengths: torch.Tensor, label_ids: list[int], option_counts: list[int], selected_layers: list[int]):
    layers = get_transformer_layers(model)
    if max(selected_layers) >= len(layers):
        raise RuntimeError(f"selected layer out of range: {selected_layers} / {len(layers)}")
    positions = (lengths - 1).to(dtype=torch.long, device=input_ids.device)
    captures: dict[int, torch.Tensor] = {}
    handles = []
    batch_idx = torch.arange(input_ids.shape[0], device=input_ids.device)

    for layer_index in selected_layers:
        def make_hook(li):
            def hook(_module, args, kwargs):
                hidden = args[0] if args else kwargs["hidden_states"]
                captures[li] = hidden[batch_idx, positions, :].detach().to("cpu", dtype=torch.float16).contiguous()
                return None
            return hook
        handles.append(layers[layer_index].register_forward_pre_hook(make_hook(layer_index), with_kwargs=True))
    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, output_hidden_states=False, return_dict=True)
        last_logits = out.logits[batch_idx, positions, :]
        recs = []
        for i, nopt in enumerate(option_counts):
            recs.append(candidate_readout_single(last_logits[i], label_ids[:nopt]))
    finally:
        for h in handles:
            h.remove()
    if set(captures) != set(selected_layers):
        raise RuntimeError(f"hidden capture incomplete: {captures.keys()} vs {selected_layers}")
    return captures, recs


def run_task(model, tok, rows, scoring, label_ids, selected_layers, batch_size: int, smoke_equivalence: bool):
    prompts = [build_prompt(r, scoring) for r in rows]
    all_hidden = {layer: [] for layer in selected_layers}
    behaviors = []
    device = embedding_device(model)

    for start in range(0, len(rows), batch_size):
        chunk_rows = rows[start:start + batch_size]
        chunk_prompts = prompts[start:start + batch_size]
        enc = tok(chunk_prompts, add_special_tokens=False, padding=True, return_tensors="pt")
        lengths = enc.attention_mask.sum(1).to(torch.long)
        ids = enc.input_ids.to(device)
        mask = enc.attention_mask.to(device)
        caps, recs = forward_batch_capture(
            model, ids, mask, lengths.to(device), label_ids,
            [len(r["options"]) for r in chunk_rows], selected_layers,
        )
        for layer in selected_layers:
            all_hidden[layer].append(caps[layer])
        for r, prompt, rec, plen in zip(chunk_rows, chunk_prompts, recs, lengths.tolist()):
            behaviors.append({
                "dataset": r["dataset"], "id": r["id"], "fold": int(r["fold"]),
                "gold_idx": int(r["gold_idx"]), "num_options": len(r["options"]),
                "prompt_token_count": int(plen), "pred_idx": int(rec["pred_idx"]),
                "correct": int(rec["pred_idx"] == int(r["gold_idx"])),
                "margin": float(rec["margin"]),
                "candidate_logits": rec["candidate_logits"],
                "candidate_probs": rec["candidate_probs"],
            })
        if (start // batch_size) % 20 == 0 or start + batch_size >= len(rows):
            print(json.dumps({"event":"collect","task":rows[0]["dataset"],"completed":min(start+batch_size,len(rows)),"total":len(rows)}), flush=True)

    hidden = {layer: torch.cat(all_hidden[layer], 0).contiguous() for layer in selected_layers}

    # Smoke-only batch invariance check. Different FP16 GEMM batch shapes may
    # induce a small common candidate-logit offset. Such an offset is irrelevant
    # to candidate probabilities, margins, predictions, and causal semantics.
    # We therefore keep raw-logit difference as a diagnostic, but guard on
    # shift-invariant logits, candidate probabilities/margins, and the captured
    # hidden state itself. This catches padding/token-position bugs without
    # rejecting ordinary low-precision batch-shape roundoff.
    eq = None
    if smoke_equivalence and rows:
        ncheck = min(3, len(rows))
        max_raw_logit_diff = 0.0
        max_centered_logit_diff = 0.0
        max_prob_diff = 0.0
        max_margin_diff = 0.0
        max_hidden_rel_rmse = 0.0
        min_hidden_cosine = 1.0
        pred_match = True
        for i in range(ncheck):
            enc = tok(prompts[i], add_special_tokens=False, return_tensors="pt")
            lengths = torch.tensor([enc.input_ids.shape[1]], dtype=torch.long, device=device)
            caps, recs = forward_batch_capture(
                model, enc.input_ids.to(device), torch.ones_like(enc.input_ids, device=device), lengths,
                label_ids, [len(rows[i]["options"])], selected_layers,
            )
            rec = recs[0]
            batched = behaviors[i]
            pred_match = pred_match and int(rec["pred_idx"]) == int(batched["pred_idx"])

            a = torch.tensor(rec["candidate_logits"], dtype=torch.float64)
            b = torch.tensor(batched["candidate_logits"], dtype=torch.float64)
            max_raw_logit_diff = max(max_raw_logit_diff, float((a - b).abs().max()))
            ac = a - a.mean(); bc = b - b.mean()
            max_centered_logit_diff = max(max_centered_logit_diff, float((ac - bc).abs().max()))

            pa = torch.tensor(rec["candidate_probs"], dtype=torch.float64)
            pb = torch.tensor(batched["candidate_probs"], dtype=torch.float64)
            max_prob_diff = max(max_prob_diff, float((pa - pb).abs().max()))
            max_margin_diff = max(max_margin_diff, abs(float(rec["margin"]) - float(batched["margin"])))

            for layer in selected_layers:
                hs = caps[layer][0].float().cpu()
                hb = hidden[layer][i].float().cpu()
                denom = float(torch.sqrt(torch.mean(hs * hs)).clamp_min(1e-12))
                rel_rmse = float(torch.sqrt(torch.mean((hs - hb) ** 2)) / denom)
                cosine = float(torch.nn.functional.cosine_similarity(hs.unsqueeze(0), hb.unsqueeze(0), dim=1)[0])
                max_hidden_rel_rmse = max(max_hidden_rel_rmse, rel_rmse)
                min_hidden_cosine = min(min_hidden_cosine, cosine)

        eq = {
            "checked_rows": ncheck,
            "pred_match": bool(pred_match),
            "max_candidate_logit_abs_diff_raw_diagnostic": max_raw_logit_diff,
            "max_candidate_logit_abs_diff_centered": max_centered_logit_diff,
            "max_candidate_prob_abs_diff": max_prob_diff,
            "max_margin_abs_diff": max_margin_diff,
            "max_hidden_relative_rmse": max_hidden_rel_rmse,
            "min_hidden_cosine": min_hidden_cosine,
            "engineering_guards": {
                "prediction_must_match": True,
                "centered_logit_atol": 0.15,
                "candidate_prob_atol": 0.02,
                "margin_atol": 0.15,
                "hidden_relative_rmse_max": 0.02,
                "hidden_cosine_min": 0.999,
            },
        }
        if (
            (not pred_match)
            or max_centered_logit_diff > 0.15
            or max_prob_diff > 0.02
            or max_margin_diff > 0.15
            or max_hidden_rel_rmse > 0.02
            or min_hidden_cosine < 0.999
        ):
            raise RuntimeError(f"batched-vs-single scoring mismatch: {eq}")
    return hidden, behaviors, eq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--target-id")
    ap.add_argument("--target-map")
    ap.add_argument("--target-index", type=int)
    ap.add_argument("--smoke-rows-per-task", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--output-root")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    reg = load_json(ws / "registry" / "phase1_mechanism_pipeline_registry_v1.json")
    scoring = load_json(ws / "protocol" / "evaluation_scoring_v1.json")
    target = load_target(reg, args.target_id, args.target_map, args.target_index)
    technical_smoke = args.smoke_rows_per_task > 0
    if args.output_root:
        out = Path(args.output_root).resolve() / "collection" / target["target_id"]
    else:
        out = ws / "outputs" / "phase1_mechanism_v1" / "collection" / target["target_id"]
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        old = load_json(manifest_path)
        if old.get("status") == "PASS" and old.get("semantic_hash") == target["semantic_hash"] and bool(old.get("technical_smoke")) == technical_smoke:
            print("COLLECTION_REUSE_PASS=true", target["target_id"])
            return
        raise RuntimeError(f"Existing non-reusable collection artifact: {manifest_path}")

    model, tok, m = load_model_and_tokenizer(reg, target)
    label_manifest = load_json(Path(m["choice_label_manifest"]))
    label_ids = validate_label_tokens(tok, label_manifest)
    selected_layers = [int(x) for x in m["selected_layers"]]
    task_records = {}
    try:
        with torch.inference_mode():
            for task_entry in reg["tasks"]:
                task = task_entry["task"]
                rows = read_jsonl(Path(task_entry["data_path"]))
                if technical_smoke:
                    # Preserve every fold in smoke: take a small deterministic prefix within each fold.
                    per_fold = max(2, int((args.smoke_rows_per_task + 4) // 5))
                    chosen = []
                    for fold in range(5):
                        chosen.extend([r for r in rows if int(r["fold"]) == fold][:per_fold])
                    rows = chosen[:max(args.smoke_rows_per_task, 10)]
                    # Ensure all folds remain represented even when trimming.
                    if set(int(r["fold"]) for r in rows) != set(range(5)):
                        raise RuntimeError(f"smoke subset lost a fold for {task}")
                hidden, behavior, eq = run_task(
                    model, tok, rows, scoring, label_ids, selected_layers,
                    batch_size=max(1, args.batch_size), smoke_equivalence=technical_smoke,
                )
                td = out / task
                atomic_torch_save(td / "hidden.pt", {
                    "format": "cfv1_layer_input_final_prompt_token_v1",
                    "target_id": target["target_id"], "task": task,
                    "row_ids": [r["id"] for r in rows], "fold_ids": [int(r["fold"]) for r in rows],
                    "layers": selected_layers, "states": hidden,
                })
                atomic_jsonl(td / "behavior.jsonl", behavior)
                task_records[task] = {
                    "rows": len(rows),
                    "hidden_path": str(td / "hidden.pt"),
                    "hidden_sha256": sha256_file(td / "hidden.pt"),
                    "behavior_path": str(td / "behavior.jsonl"),
                    "behavior_sha256": sha256_file(td / "behavior.jsonl"),
                    "batch_single_equivalence": eq,
                }
                gc.collect(); torch.cuda.empty_cache()
    finally:
        free_model(model)

    manifest = {
        "status": "PASS", "artifact_type": "collection", "target_id": target["target_id"],
        "side": target["side"], "model_tag": target["model_tag"], "condition_id": target.get("condition_id"),
        "semantic_hash": target["semantic_hash"], "semantic_identity": target["semantic_identity"],
        "technical_smoke": technical_smoke, "selected_layers": selected_layers,
        "batch_size": int(max(1, args.batch_size)), "padding_side": tok.padding_side,
        "tasks": task_records, "source_code_sha256": source_sha(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    atomic_json(manifest_path, manifest)
    print("COLLECTION_PASS=true", target["target_id"], "technical_smoke=", technical_smoke)


if __name__ == "__main__":
    main()
