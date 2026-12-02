#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/path/to/root")
PROJ = ROOT / "workspace"
OV = PROJ / "open_vocab_v1"
MECH = OV / "mechanism_v1"
P2 = PROJ / "p2_candidate_interface_v1"

sys.path.insert(0, str(MECH / "src"))

from ov_common import (  # noqa: E402
    TASKS,
    aligned_folds,
    get_causal_target,
    get_quant_registry,
    load_collection,
    load_quant_modules,
    load_token_cache,
    mechanism_contract,
    mechanism_registry,
    o1_full_vocab_top1,
    pad_batch,
    select_smoke_indices,
    stratified_limit_indices,
)

KS = [2, 4, 16, 128]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save_json(p: Path, obj: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, p)


def save_pt(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)


def restricted_top1(logits: torch.Tensor, candidate_ids: torch.Tensor) -> torch.Tensor:
    # Match the formal decision convention: topk(k=2).indices[...,0],
    # but after restricting logits to the frozen candidate interface.
    z = logits.gather(1, candidate_ids).float()
    local = torch.topk(z, k=2, dim=-1).indices[:, 0]
    return candidate_ids.gather(1, local[:, None]).squeeze(1)


ap = argparse.ArgumentParser()
ap.add_argument("--cell-index", type=int, default=20)
args = ap.parse_args()

worker = Path(__file__).resolve()
reg = mechanism_registry()
contract = mechanism_contract()
cell = reg["cells"][args.cell_index]

if cell["quantizer"] != "gptq":
    raise RuntimeError("P2 v1 smoke is GPTQ-only")
if int(cell["depth_index"]) != 2:
    raise RuntimeError("P2 v1 smoke requires final sampled layer")

model_tag = cell["model_tag"]
cid = cell["condition_id"]
layer = int(cell["layer"])

root_cand = P2 / "candidates" / "smoke" / cid
root_dec = P2 / "decisions" / "smoke" / cid
manifest_path = root_cand / "manifest.json"

manifest = {
    "status": "RUNNING",
    "artifact_type": "p2_candidate_interface_smoke_v1",
    "cell_index": args.cell_index,
    "model_tag": model_tag,
    "condition_id": cid,
    "layer": layer,
    "candidate_definition": "FP top-K tokens before quantization/intervention",
    "candidate_sizes": KS + ["full"],
    "worker_sha256": sha256_file(worker),
    "host": os.uname().nodename,
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "torch_version": torch.__version__,
    "torch_cuda_version": torch.version.cuda,
}

try:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    gpu = torch.cuda.get_device_name(0)
    manifest["gpu"] = gpu
    if "L40S" not in gpu:
        raise RuntimeError(f"P2 L40S smoke expected L40S, got {gpu}")

    qreg = get_quant_registry("gptq")
    causal, pipe = load_quant_modules("gptq")
    target = get_causal_target(qreg, cid, layer)

    torch.cuda.reset_peak_memory_stats()

    fp, q, tok, _m, _c = causal.load_models(qreg, target)
    fp.eval()
    q.eval()
    fp.config.use_cache = False
    q.config.use_cache = False

    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError("no pad/eos")
        tok.pad_token = tok.eos_token

    pad_id = int(tok.pad_token_id)

    fp_device = pipe.embedding_device(fp)
    q_device = pipe.embedding_device(q)
    if str(fp_device) != str(q_device):
        raise RuntimeError(f"FP/Q embedding device mismatch: {fp_device} vs {q_device}")
    device = fp_device

    source_bs = int(contract["execution"]["causal_row_batch"])
    if source_bs != 8:
        raise RuntimeError(f"unexpected O1 source batch size {source_bs}")

    mf = int(contract["smoke"]["causal_max_flips_per_task"])
    ms = int(contract["smoke"]["causal_max_stable_per_task"])
    fisher_n = int(contract["smoke"]["fisher_rows_per_fold_per_task"])

    task_manifest = {}

    for task in TASKS:
        fc = load_collection(cell["fp_target_id"], task)
        qc = load_collection(cell["q_target_id"], task)

        if fc["row_ids"] != qc["row_ids"]:
            raise RuntimeError(f"row mismatch {task}")

        tc = load_token_cache(model_tag, task)
        if tc["row_ids"] != fc["row_ids"]:
            raise RuntimeError(f"token-cache mismatch {task}")

        rows = fc["row_ids"]
        folds = aligned_folds(task, rows)

        fp_expected = fc["behavior"]["pred_token_id"].numpy().astype(np.int64)
        q_expected = qc["behavior"]["pred_token_id"].numpy().astype(np.int64)

        flips = np.nonzero(fp_expected != q_expected)[0].astype(np.int64)
        stable = np.nonzero(fp_expected == q_expected)[0].astype(np.int64)

        causal_flip = stratified_limit_indices(flips, folds, mf)
        causal_stable = stratified_limit_indices(stable, folds, ms)
        causal_idx = np.asarray(
            sorted(set(causal_flip.tolist() + causal_stable.tolist())),
            dtype=np.int64,
        )

        fisher_idx = np.asarray(
            select_smoke_indices(rows, folds, fisher_n),
            dtype=np.int64,
        )

        selected = np.asarray(
            sorted(set(causal_idx.tolist() + fisher_idx.tolist())),
            dtype=np.int64,
        )
        selected_set = set(int(x) for x in selected)
        out_pos = {int(g): i for i, g in enumerate(selected)}

        S = len(selected)

        candidate_ids = torch.empty((S, 128), dtype=torch.int32)
        candidate_logits = torch.empty((S, 128), dtype=torch.float32)

        fp_full = torch.empty(S, dtype=torch.int32)
        q_full = torch.empty(S, dtype=torch.int32)

        fp_restricted = {
            k: torch.empty(S, dtype=torch.int32)
            for k in KS
        }
        q_restricted = {
            k: torch.empty(S, dtype=torch.int32)
            for k in KS
        }

        starts = sorted(set((int(i) // source_bs) * source_bs for i in selected))

        for start in starts:
            stop = min(len(rows), start + source_bs)
            full_idx = list(range(start, stop))

            ids, mask, pos = pad_batch(
                [tc["token_lists"][i] for i in full_idx],
                pad_id,
                device,
            )

            B = len(full_idx)
            ar = torch.arange(B, device=device)

            with torch.inference_mode():
                out_fp = fp(
                    input_ids=ids,
                    attention_mask=mask,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                out_q = q(
                    input_ids=ids,
                    attention_mask=mask,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )

                lf = out_fp.logits[ar, pos, :].float()
                lq = out_q.logits[ar, pos, :].float()

                full_fp_block = o1_full_vocab_top1(lf)
                full_q_block = o1_full_vocab_top1(lq)

                vals128, ids128 = torch.topk(
                    lf,
                    k=128,
                    dim=-1,
                )

                fp_k_block = {}
                q_k_block = {}

                for k in KS:
                    ck = ids128[:, :k]
                    fp_k_block[k] = restricted_top1(lf, ck)
                    q_k_block[k] = restricted_top1(lq, ck)

            for local, gi in enumerate(full_idx):
                if gi not in selected_set:
                    continue

                oi = out_pos[gi]

                candidate_ids[oi] = ids128[local].detach().cpu().to(torch.int32)
                candidate_logits[oi] = vals128[local].detach().cpu().float()

                fp_full[oi] = full_fp_block[local].detach().cpu().to(torch.int32)
                q_full[oi] = full_q_block[local].detach().cpu().to(torch.int32)

                for k in KS:
                    fp_restricted[k][oi] = (
                        fp_k_block[k][local].detach().cpu().to(torch.int32)
                    )
                    q_restricted[k][oi] = (
                        q_k_block[k][local].detach().cpu().to(torch.int32)
                    )

            del ids, mask, pos, out_fp, out_q, lf, lq
            del full_fp_block, full_q_block, vals128, ids128
            gc.collect()
            torch.cuda.empty_cache()

        expected_fp_sel = torch.from_numpy(fp_expected[selected]).to(torch.int32)
        expected_q_sel = torch.from_numpy(q_expected[selected]).to(torch.int32)

        bad_fp_full = int((fp_full != expected_fp_sel).sum())
        bad_q_full = int((q_full != expected_q_sel).sum())
        bad_candidate_top1 = int(
            (candidate_ids[:, 0] != expected_fp_sel).sum()
        )

        if bad_fp_full or bad_q_full or bad_candidate_top1:
            raise RuntimeError(
                f"{task} full/candidate anchor mismatch: "
                f"fp={bad_fp_full} q={bad_q_full} "
                f"cand_top1={bad_candidate_top1}"
            )

        # Because candidates are FP top-K, FP restricted decision must be
        # identical to FP full-vocabulary top1 for every K.
        fp_restricted_bad = {}
        for k in KS:
            nbad = int((fp_restricted[k] != expected_fp_sel).sum())
            fp_restricted_bad[str(k)] = nbad
            if nbad:
                raise RuntimeError(
                    f"{task} FP restricted decision drift K={k}: {nbad}/{S}"
                )

        # Verify strict prefix nesting by construction.
        for a, b in zip(KS[:-1], KS[1:]):
            if not torch.equal(candidate_ids[:, :a], candidate_ids[:, :b][:, :a]):
                raise RuntimeError(f"{task} candidate nesting failure {a}->{b}")

        causal_pos = torch.tensor(
            [out_pos[int(i)] for i in causal_idx],
            dtype=torch.long,
        )

        restricted_stats = {}
        for k in KS:
            qk = q_restricted[k]
            flips_all_selected = int((fp_restricted[k] != qk).sum())
            flips_causal_rows = int(
                (
                    fp_restricted[k].index_select(0, causal_pos)
                    != qk.index_select(0, causal_pos)
                ).sum()
            )
            q_matches_full = int((qk == expected_q_sel).sum())

            restricted_stats[str(k)] = {
                "restricted_flips_selected_union": flips_all_selected,
                "restricted_flips_causal_smoke_rows": flips_causal_rows,
                "q_matches_full_vocab_selected_union": q_matches_full,
                "selected_union_rows": S,
                "causal_smoke_rows": int(len(causal_idx)),
            }

        cand_path = root_cand / f"{task}.pt"
        dec_path = root_dec / f"{task}.pt"

        save_pt(
            cand_path,
            {
                "format": "p2_fp_top128_candidate_smoke_v1",
                "model_tag": model_tag,
                "condition_id_used_for_selection": cid,
                "task": task,
                "all_row_count": len(rows),
                "selected_row_indices": torch.from_numpy(selected),
                "selected_row_ids": [rows[int(i)] for i in selected],
                "causal_smoke_row_indices": torch.from_numpy(causal_idx),
                "fisher_smoke_row_indices": torch.from_numpy(fisher_idx),
                "fp_top128_token_ids": candidate_ids,
                "fp_top128_logits": candidate_logits,
                "candidate_definition": "FP top-K prefix",
                "candidate_sizes": KS,
            },
        )

        save_pt(
            dec_path,
            {
                "format": "p2_restricted_baseline_smoke_v1",
                "model_tag": model_tag,
                "condition_id": cid,
                "task": task,
                "selected_row_indices": torch.from_numpy(selected),
                "fp_full_pred": fp_full,
                "q_full_pred": q_full,
                "fp_restricted_pred": {
                    str(k): fp_restricted[k]
                    for k in KS
                },
                "q_restricted_pred": {
                    str(k): q_restricted[k]
                    for k in KS
                },
            },
        )

        task_manifest[task] = {
            "selected_union_rows": S,
            "causal_smoke_rows": int(len(causal_idx)),
            "fisher_smoke_rows": int(len(fisher_idx)),
            "full_fp_mismatches": bad_fp_full,
            "full_q_mismatches": bad_q_full,
            "candidate_top1_mismatches": bad_candidate_top1,
            "fp_restricted_mismatches": fp_restricted_bad,
            "restricted_stats": restricted_stats,
            "candidate_path": str(cand_path),
            "candidate_sha256": sha256_file(cand_path),
            "decision_path": str(dec_path),
            "decision_sha256": sha256_file(dec_path),
        }

        print(
            json.dumps(
                {
                    "event": "P2_CANDIDATE_TASK_PASS",
                    "task": task,
                    **task_manifest[task],
                }
            ),
            flush=True,
        )

        del fc, qc, tc
        del candidate_ids, candidate_logits
        del fp_full, q_full, fp_restricted, q_restricted
        gc.collect()
        torch.cuda.empty_cache()

    manifest["tasks"] = task_manifest
    manifest["peak_memory_allocated_bytes"] = int(
        torch.cuda.max_memory_allocated()
    )
    manifest["status"] = "PASS"

    save_json(manifest_path, manifest)

    print(
        "P2_CANDIDATE_SMOKE_PASS=true",
        f"cell={args.cell_index}",
        f"model={model_tag}",
        flush=True,
    )

except Exception as e:
    manifest["status"] = "FAIL"
    manifest["error_type"] = type(e).__name__
    manifest["error"] = str(e)
    manifest["traceback"] = traceback.format_exc()
    try:
        manifest["peak_memory_allocated_bytes"] = int(
            torch.cuda.max_memory_allocated()
        )
    except Exception:
        pass
    save_json(manifest_path, manifest)
    print("P2_CANDIDATE_SMOKE_PASS=false", repr(e), flush=True)
    raise

finally:
    for name in ("q", "fp"):
        if name in globals():
            try:
                del globals()[name]
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
