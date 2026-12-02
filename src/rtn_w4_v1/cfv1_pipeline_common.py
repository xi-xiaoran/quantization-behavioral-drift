#!/usr/bin/env python3
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

EPS = 1e-12
TASKS = (
    "arc_challenge",
    "squad2_answerability",
    "truthfulqa_mc",
    "hellaswag",
    "piqa",
)
LABELS = "ABCDEFGHIJKLM"
AMBIENT_RANDOM_SEEDS = (11, 23, 47)
WITHIN_SHARED_RANDOM_SEEDS = (101, 211, 307)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_jsonable(obj: Any) -> str:
    b = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise RuntimeError(f"{path}: blank line {line_no}")
            rows.append(json.loads(line))
    return rows


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def require_stage_audit(ws: Path, stage: str, marker: str) -> None:
    p = ws / "manifests" / f"{stage}_audit.log"
    if not p.is_file() or marker not in p.read_text(encoding="utf-8"):
        raise RuntimeError(f"Missing frozen prerequisite marker {marker}: {p}")


def stable_depth_layer(num_hidden_layers: int, fraction: float) -> int:
    if num_hidden_layers <= 0:
        raise ValueError(num_hidden_layers)
    if not (0.0 <= fraction <= 1.0):
        raise ValueError(fraction)
    target = fraction * (num_hidden_layers - 1)
    lo = int(math.floor(target))
    hi = int(math.ceil(target))
    # Exact tie -> later block.
    return hi if (target - lo) >= (hi - target) else lo


def build_prompt(row: dict[str, Any], scoring: dict[str, Any]) -> str:
    opts = list(row["options"])
    if len(opts) > len(LABELS):
        raise RuntimeError(f"{row['dataset']}/{row['id']}: >13 options")
    choices = "\n".join(scoring["choice_format"].format(label=LABELS[i], option=str(o)) for i, o in enumerate(opts))
    if row["dataset"] == "hellaswag":
        templ = scoring["prompt_templates"]["hellaswag"]
        return templ.format(stem=row["stem"], choices=choices)
    context = row.get("context")
    if context is not None and str(context) != "":
        templ = scoring["prompt_templates"]["with_context"]
        return templ.format(context=context, stem=row["stem"], choices=choices)
    templ = scoring["prompt_templates"]["default"]
    return templ.format(stem=row["stem"], choices=choices)


def candidate_readout_single(logits: torch.Tensor, option_token_ids: list[int]) -> dict[str, Any]:
    ids = torch.tensor(option_token_ids, dtype=torch.long, device=logits.device)
    c = logits.index_select(-1, ids).float()
    p = torch.softmax(c, dim=-1)
    # torch.argmax is deterministic lowest-index on ties.
    pred = int(torch.argmax(c).detach().cpu())
    if c.numel() >= 2:
        top2 = torch.topk(c, 2).values
        margin = float((top2[0] - top2[1]).detach().cpu())
    else:
        margin = 0.0
    return {
        "candidate_logits": [float(x) for x in c.detach().cpu().tolist()],
        "candidate_probs": [float(x) for x in p.detach().cpu().tolist()],
        "pred_idx": pred,
        "margin": margin,
    }


def js_div(p: list[float], q: list[float]) -> float:
    a = np.asarray(p, dtype=np.float64)
    b = np.asarray(q, dtype=np.float64)
    a = np.clip(a, EPS, None); b = np.clip(b, EPS, None)
    a /= a.sum(); b /= b.sum(); m = 0.5 * (a + b)
    return float(0.5 * np.sum(a * np.log(a / m)) + 0.5 * np.sum(b * np.log(b / m)))


def get_transformer_layers(model: Any) -> Any:
    candidates = []
    # GPTQModel BaseGPTQModel -> HF causal LM -> backbone -> layers.
    if hasattr(model, "model"):
        candidates.append(getattr(model, "model"))
    candidates.append(model)
    for obj in list(candidates):
        if hasattr(obj, "model"):
            candidates.append(getattr(obj, "model"))
    for obj in candidates:
        if hasattr(obj, "layers"):
            return obj.layers
        if hasattr(obj, "decoder") and hasattr(obj.decoder, "layers"):
            return obj.decoder.layers
        if hasattr(obj, "transformer") and hasattr(obj.transformer, "h"):
            return obj.transformer.h
    raise RuntimeError(f"Could not locate transformer layers for {type(model)}")


def embedding_device(model: Any) -> torch.device:
    return model.get_input_embeddings().weight.device


def free_model(model: Any) -> None:
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def projection(v: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    if basis.numel() == 0 or basis.shape[1] == 0:
        return torch.zeros_like(v)
    b = basis.to(dtype=v.dtype, device=v.device)
    if v.ndim == 1:
        return b @ (b.T @ v)
    return (v @ b) @ b.T


def match_norm(v: torch.Tensor, target: float | torch.Tensor) -> torch.Tensor:
    if isinstance(target, torch.Tensor):
        target_f = float(target.detach().cpu())
    else:
        target_f = float(target)
    n = float(v.norm().detach().cpu())
    if n <= EPS or target_f <= EPS:
        return torch.zeros_like(v)
    return v * (target_f / n)


def random_orthonormal_basis(d: int, k: int, seed: int) -> torch.Tensor:
    if k <= 0:
        return torch.empty(d, 0, dtype=torch.float32)
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64), mode="reduced")
    return q.float().contiguous()


def random_rotation(k: int, seed: int) -> torch.Tensor:
    if k <= 0:
        return torch.empty(0, 0, dtype=torch.float32)
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    q, _ = torch.linalg.qr(torch.randn(k, k, generator=g, dtype=torch.float64))
    return q.float().contiguous()


def projector_overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0 or b.numel() == 0 or a.shape[1] == 0 or b.shape[1] == 0:
        return 0.0
    s = torch.linalg.svdvals(a.double().T @ b.double()).clamp(0, 1)
    return float((s.square().sum() / min(a.shape[1], b.shape[1])).cpu())


def rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        rr = 0.5 * (i + j - 1) + 1
        r[order[i:j]] = rr
        i = j
    return r


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    a = rankdata(x); b = rankdata(y)
    a -= a.mean(); b -= b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / den) if den > EPS else 0.0


def block_permutation(blocks: dict[str, tuple[np.ndarray, np.ndarray]], seed: int, n: int = 100000) -> dict[str, Any]:
    if not blocks:
        return {"per_block_rho": {}, "mean_rho": None, "one_sided_positive_p": None, "two_sided_p": None, "samples": n}
    obs_by = {k: spearman(v[0], v[1]) for k, v in blocks.items()}
    obs = float(np.mean(list(obs_by.values())))
    rng = np.random.default_rng(seed)
    ge = 0; geabs = 0
    for _ in range(n):
        rs = [spearman(x, y[rng.permutation(len(y))]) for x, y in blocks.values()]
        z = float(np.mean(rs))
        ge += int(z >= obs - 1e-12)
        geabs += int(abs(z) >= abs(obs) - 1e-12)
    return {
        "per_block_rho": obs_by,
        "mean_rho": obs,
        "one_sided_positive_p": (ge + 1) / (n + 1),
        "two_sided_p": (geabs + 1) / (n + 1),
        "samples": n,
        "plus_one_correction": True,
    }


def pct_ci(x: np.ndarray, lo: float = 2.5, hi: float = 97.5) -> list[float] | None:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def fit_shared_balanced(
    task_mats: dict[str, torch.Tensor],
    rho: float,
    tau_k: float,
    m_shared: int,
    max_shared_dim: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Faithful discovery estimator, with invalid legacy captured-variance metadata removed."""
    centered: dict[str, torch.Tensor] = {}
    scaled = []
    d = None
    for task in TASKS:
        x = task_mats[task].float().contiguous()
        if x.shape[0] < 10:
            raise RuntimeError(f"Too few basis-fit rows for {task}: {tuple(x.shape)}")
        if d is None:
            d = int(x.shape[1])
        if int(x.shape[1]) != d:
            raise RuntimeError("Hidden dimension mismatch")
        c = x - x.mean(0)
        centered[task] = c
        scaled.append(c / math.sqrt(float(x.shape[0])))
    pooled = torch.cat(scaled, 0).to(device=device, dtype=torch.float32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    _u, s, vh = torch.linalg.svd(pooled, full_matrices=False)
    var = s.square(); total = var.sum().clamp_min(EPS)
    cumulative = torch.cumsum(var, 0) / total
    k = int(torch.searchsorted(cumulative, torch.tensor(rho, device=device, dtype=cumulative.dtype))) + 1
    k = max(1, min(k, int(vh.shape[0])))
    pooled_basis = vh[:k].T.contiguous()
    rels = []
    for task in TASKS:
        z = centered[task].to(device=device, dtype=torch.float32) @ pooled_basis
        vv = z.var(0, unbiased=False)
        rels.append(vv / vv.sum().clamp_min(EPS))
    rel = torch.stack(rels, 0)
    tau = float(tau_k / k)
    support = (rel >= tau).sum(0) >= int(m_shared)
    idx = torch.nonzero(support, as_tuple=False).flatten()
    if idx.numel() > max_shared_dim:
        # Discovery rule: maximize weakest task support, then restore pooled-PCA order.
        score = rel[:, idx].amin(0)
        idx = idx[torch.argsort(score, descending=True)[:max_shared_dim]]
        idx = idx.sort().values
    basis = pooled_basis[:, idx].float().cpu().contiguous() if idx.numel() else torch.empty(int(d), 0, dtype=torch.float32)
    return {
        "basis": basis,
        "retained_pooled_pca_k": int(k),
        "shared_k": int(idx.numel()),
        "tau": tau,
        "relative_variance_selected": rel[:, idx].float().cpu().contiguous() if idx.numel() else torch.empty(len(TASKS), 0),
        "captured_variance_fraction": None,
        "captured_variance_fraction_note": "intentionally not reported; legacy discovery metadata field was invalid",
    }


def choose_rank_plan(rank_grid: list[int], fold_shared_ranks: list[int]) -> dict[str, Any]:
    if len(fold_shared_ranks) == 0:
        raise RuntimeError("No folds")
    min_k = int(min(fold_shared_ranks))
    tested = [int(r) for r in rank_grid if int(r) <= min_k]
    # Every row gets a full-available reference using its own fold's entire frozen shared basis.
    all_same = len(set(int(x) for x in fold_shared_ranks)) == 1
    full_equiv = int(fold_shared_ranks[0]) if all_same and int(fold_shared_ranks[0]) in tested else None
    return {
        "min_shared_rank_across_folds": min_k,
        "tested_grid_ranks": tested,
        "unavailable_grid_ranks": [int(r) for r in rank_grid if int(r) > min_k],
        "full_available_reference": True,
        "full_reference_rank_by_fold": [int(x) for x in fold_shared_ranks],
        "full_equivalent_grid_rank": full_equiv,
        "random_control_at_full_equivalent_rank": False,
    }
