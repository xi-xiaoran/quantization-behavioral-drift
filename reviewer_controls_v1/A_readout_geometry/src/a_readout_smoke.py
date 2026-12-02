#!/usr/bin/env python3

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
RC = WS / "reviewer_controls_v1"
OUT = RC / "A_readout_geometry/results/summary/a_readout_smoke.json"

sys.path.insert(0, str(WS / "src"))

from cfv1_pipeline_common import (
    TASKS,
    build_prompt,
    get_transformer_layers,
    load_json,
    match_norm,
    projection,
    read_jsonl,
)
from cfv1_causal import (
    load_models,
    run_patch_grid,
    validate_label_ids,
)

MODEL_TAG = "qwen25_7b_instruct"
CONDITION_ID = "gptq-w4a16-g128__qwen25_7b_instruct__calib-c4_v1"
LAYER = 27
ROWS_PER_TASK = 2
CORE_RANK = 16

FORMAL = WS / "outputs/phase1_mechanism_v1"


def orth_basis(x: torch.Tensor, tol: float = 1e-7):
    # x: [d, m]
    if x.numel() == 0 or x.shape[1] == 0:
        return torch.empty(
            x.shape[0], 0, device=x.device, dtype=torch.float32
        )

    u, s, _ = torch.linalg.svd(
        x.float(),
        full_matrices=False,
    )

    if s.numel() == 0:
        return u[:, :0]

    threshold = max(
        tol,
        float(s[0]) * max(x.shape) * torch.finfo(torch.float32).eps,
    )
    rank = int((s > threshold).sum().item())
    return u[:, :rank].contiguous()


def local_jacobian_basis(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer: int,
    candidate_ids: list[int],
):
    layers = get_transformer_layers(model)
    block = layers[layer]
    holder = {}

    def pre_hook(module, args):
        x = args[0].detach().clone().requires_grad_(True)
        holder["x"] = x
        return (x,) + tuple(args[1:])

    handle = block.register_forward_pre_hook(pre_hook)

    try:
        with torch.enable_grad():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            pos = int(attention_mask[0].sum().item()) - 1
            logits = out.logits[0, pos]

            x = holder["x"]
            grads = []
            ref = int(candidate_ids[0])

            for cid in candidate_ids[1:]:
                scalar = logits[int(cid)] - logits[ref]
                grad = torch.autograd.grad(
                    scalar,
                    x,
                    retain_graph=True,
                    create_graph=False,
                    allow_unused=False,
                )[0][0, pos].float()
                grads.append(grad)

            G = torch.stack(grads, dim=1)
            J = orth_basis(G)

            fp_candidate_logits = (
                logits[
                    torch.tensor(
                        candidate_ids,
                        device=logits.device,
                        dtype=torch.long,
                    )
                ]
                .detach()
                .float()
                .cpu()
            )
    finally:
        handle.remove()

    return J.detach().cpu(), fp_candidate_logits


def projector_stats(B: torch.Tensor, J: torch.Tensor):
    if B.shape[1] == 0 or J.shape[1] == 0:
        return {
            "trace_overlap": 0.0,
            "normalized_overlap_minrank": 0.0,
            "fraction_core_subspace_in_readout": 0.0,
            "fraction_readout_in_core": 0.0,
        }

    cross = B.T.float() @ J.float()
    trace = float(cross.square().sum())

    return {
        "trace_overlap": trace,
        "normalized_overlap_minrank":
            trace / float(min(B.shape[1], J.shape[1])),
        "fraction_core_subspace_in_readout":
            trace / float(B.shape[1]),
        "fraction_readout_in_core":
            trace / float(J.shape[1]),
    }


def main():
    reg = load_json(
        WS / "registry/phase1_mechanism_pipeline_registry_v1.json"
    )
    scoring = load_json(
        WS / "protocol/evaluation_scoring_v1.json"
    )

    target = next(
        x for x in reg["causal_targets"]
        if x["condition_id"] == CONDITION_ID
        and int(x["layer"]) == LAYER
    )

    fp_collect = FORMAL / "collection" / f"fp__{MODEL_TAG}"
    q_collect = FORMAL / "collection" / f"q__{CONDITION_ID}"

    fp_basis_payload = torch.load(
        FORMAL / "basis" / f"fp__{MODEL_TAG}" / "bases.pt",
        map_location="cpu",
        weights_only=False,
    )

    fp, q, tok, model_entry, _ = load_models(reg, target)

    label_ids = validate_label_ids(tok, model_entry)
    pad_id = int(tok.pad_token_id)

    results = []

    try:
        for task_entry in reg["tasks"]:
            task = task_entry["task"]

            rows = read_jsonl(Path(task_entry["data_path"]))

            fh = torch.load(
                fp_collect / task / "hidden.pt",
                map_location="cpu",
                weights_only=False,
            )
            qh = torch.load(
                q_collect / task / "hidden.pt",
                map_location="cpu",
                weights_only=False,
            )

            fbeh = read_jsonl(fp_collect / task / "behavior.jsonl")
            qbeh = read_jsonl(q_collect / task / "behavior.jsonl")

            if fh["row_ids"] != qh["row_ids"]:
                raise RuntimeError(f"row mismatch: {task}")

            row_map = {r["id"]: r for r in rows}
            rows = [row_map[rid] for rid in fh["row_ids"]]

            fp_pred = np.asarray(
                [int(x["pred_idx"]) for x in fbeh],
                dtype=np.int16,
            )
            q_pred = np.asarray(
                [int(x["pred_idx"]) for x in qbeh],
                dtype=np.int16,
            )

            flip_idx = np.nonzero(fp_pred != q_pred)[0]

            if len(flip_idx) == 0:
                raise RuntimeError(f"no natural flip in {task}")

            selected = flip_idx[:ROWS_PER_TASK]

            for idx in selected:
                idx = int(idx)
                row = rows[idx]
                fold = int(fh["fold_ids"][idx])
                nopt = len(row["options"])

                prompt = build_prompt(row, scoring)
                token_list = tok(
                    prompt,
                    add_special_tokens=False,
                ).input_ids

                ids = torch.tensor(
                    [token_list],
                    dtype=torch.long,
                    device=torch.device("cuda:0"),
                )
                mask = torch.ones_like(ids)

                J, fp_cand_logits = local_jacobian_basis(
                    fp,
                    ids,
                    mask,
                    LAYER,
                    label_ids[:nopt],
                )

                expected_rank = nopt - 1
                if J.shape[1] != expected_rank:
                    raise RuntimeError(
                        f"Jacobian rank mismatch: "
                        f"task={task} nopt={nopt} "
                        f"rank={J.shape[1]}"
                    )

                fp_state = fh["states"][LAYER][idx].float()
                q_state = qh["states"][LAYER][idx].float()
                delta = fp_state - q_state

                B = (
                    fp_basis_payload["layers"][str(LAYER)][str(fold)]["basis"]
                    .float()
                )

                if B.shape[1] < CORE_RANK:
                    raise RuntimeError(
                        f"shared rank {B.shape[1]} < {CORE_RANK}"
                    )

                B16 = B[:, :CORE_RANK]

                core = projection(delta, B16)
                readout = projection(delta, J)

                readout_nm = match_norm(
                    readout,
                    float(core.norm()),
                )

                core_orth = core - projection(core, J)

                if float(core_orth.norm()) > 0:
                    core_orth_nm = match_norm(
                        core_orth,
                        float(core.norm()),
                    )
                else:
                    core_orth_nm = core_orth.clone()

                patches = torch.stack(
                    [
                        core,
                        readout,
                        readout_nm,
                        core_orth,
                        core_orth_nm,
                        delta,
                    ],
                    dim=0,
                ).unsqueeze(0)

                names = [
                    "quant_core_r16",
                    "local_readout_raw",
                    "local_readout_normmatch_core",
                    "quant_core_minus_local_readout_raw",
                    "quant_core_minus_local_readout_normmatch",
                    "full_residual",
                ]

                qpatched, _ = run_patch_grid(
                    q,
                    [token_list],
                    [nopt],
                    label_ids,
                    LAYER,
                    patches,
                    names,
                    pad_id,
                    len(names),
                )

                fpatched, _ = run_patch_grid(
                    fp,
                    [token_list],
                    [nopt],
                    label_ids,
                    LAYER,
                    -patches,
                    names,
                    pad_id,
                    len(names),
                )

                overlap = projector_stats(B16, J)

                results.append({
                    "task": task,
                    "row_id": row["id"],
                    "fold": fold,
                    "option_count": nopt,
                    "jacobian_rank": int(J.shape[1]),
                    "core_rank": CORE_RANK,
                    "fp_pred": int(fp_pred[idx]),
                    "q_pred": int(q_pred[idx]),
                    "fp_candidate_logits":
                        [float(x) for x in fp_cand_logits],
                    "norms": {
                        "delta": float(delta.norm()),
                        "core_r16": float(core.norm()),
                        "local_readout": float(readout.norm()),
                        "core_minus_readout":
                            float(core_orth.norm()),
                    },
                    "subspace_overlap": overlap,
                    "methods": names,
                    "q_patched_predictions":
                        [int(x) for x in qpatched[0].tolist()],
                    "fp_patched_predictions":
                        [int(x) for x in fpatched[0].tolist()],
                })

    finally:
        del q
        del fp
        torch.cuda.empty_cache()

    if len(results) < 5:
        raise RuntimeError(
            f"too few readout smoke rows: {len(results)}"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "status": "PASS",
        "artifact_type": "A_readout_geometry_smoke",
        "scientific_status": "SMOKE_NOT_FORMAL",
        "model_tag": MODEL_TAG,
        "condition_id": CONDITION_ID,
        "layer": LAYER,
        "depth_fraction": 1.0,
        "core_rank": CORE_RANK,
        "rows": results,
    }

    OUT.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("A_READOUT_SMOKE_PASS=true")
    print(f"rows={len(results)}")
    print(f"output={OUT}")


if __name__ == "__main__":
    main()
