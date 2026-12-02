#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
RC = WS / "reviewer_controls_v1"

FORMAL_ROOTS = {
    "gptq": WS / "outputs/phase1_mechanism_v1",
    "awq": WS / "outputs/phase1_mechanism_awq_w4_v1",
    "rtn": WS / "outputs/phase1_mechanism_rtn_w4_v1",
}
REGISTRY_PATHS = {
    "gptq": WS / "registry/phase1_mechanism_pipeline_registry_v1.json",
    "awq": WS / "awq_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json",
    "rtn": WS / "rtn_formal_workspace_v1/registry/phase1_mechanism_pipeline_registry_v1.json",
}
SOURCE_DIRS = {
    "gptq": WS / "src",
    "awq": WS / "src/awq_w4_v1",
    "rtn": WS / "src/rtn_w4_formal_v1",
}
TASKS = [
    "arc_challenge",
    "squad2_answerability",
    "truthfulqa_mc",
    "hellaswag",
    "piqa",
]
SEED = 4242

def load_json(path: Path | str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path: Path | str, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, p)

def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out

def save_torch(path: Path | str, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)

def sha256_file(path: Path | str, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def stable_fold(row_id: str, seed: int = SEED, n_folds: int = 5) -> int:
    s = f"{seed}|{row_id}".encode("utf-8")
    return int(hashlib.sha256(s).hexdigest()[:16], 16) % n_folds

def formal_registry() -> dict[str, Any]:
    p = RC / "shared/formal_registry_v1.json"
    if not p.is_file():
        raise RuntimeError(f"Missing formal registry: {p}")
    return load_json(p)

def load_quant_modules(quantizer: str):
    src = str(SOURCE_DIRS[quantizer])
    # Worker processes handle only one quantizer. Put its frozen source first.
    sys.path.insert(0, src)
    causal = importlib.import_module("cfv1_causal")
    pipe = importlib.import_module("cfv1_pipeline_common")
    return causal, pipe

def get_quant_registry(quantizer: str) -> dict[str, Any]:
    return load_json(REGISTRY_PATHS[quantizer])

def get_model_entry(reg: dict[str, Any], model_tag: str) -> dict[str, Any]:
    hits = [x for x in reg["models"] if x["model_tag"] == model_tag]
    if len(hits) != 1:
        raise RuntimeError(f"model not unique: {model_tag}")
    return hits[0]

def get_condition_entry(reg: dict[str, Any], condition_id: str) -> dict[str, Any]:
    hits = [x for x in reg["conditions"] if x["condition_id"] == condition_id]
    if len(hits) != 1:
        raise RuntimeError(f"condition not unique: {condition_id}")
    return hits[0]

def get_causal_target(reg: dict[str, Any], condition_id: str, layer: int) -> dict[str, Any]:
    hits = [
        x for x in reg["causal_targets"]
        if x["condition_id"] == condition_id and int(x["layer"]) == int(layer)
    ]
    if len(hits) != 1:
        raise RuntimeError(f"causal target not unique: {condition_id} layer={layer}, n={len(hits)}")
    return hits[0]

def canonical_fp_collection(model_tag: str) -> Path:
    return FORMAL_ROOTS["gptq"] / "collection" / f"fp__{model_tag}"

def canonical_fp_basis(model_tag: str) -> Path:
    return FORMAL_ROOTS["gptq"] / "basis" / f"fp__{model_tag}"

def condition_collection(quantizer: str, condition_id: str) -> Path:
    return FORMAL_ROOTS[quantizer] / "collection" / f"q__{condition_id}"

def condition_fp_collection(quantizer: str, model_tag: str) -> Path:
    return FORMAL_ROOTS[quantizer] / "collection" / f"fp__{model_tag}"

def condition_fp_basis(quantizer: str, model_tag: str) -> Path:
    return FORMAL_ROOTS[quantizer] / "basis" / f"fp__{model_tag}"

def condition_q_basis(quantizer: str, condition_id: str) -> Path:
    return FORMAL_ROOTS[quantizer] / "basis" / f"q__{condition_id}"

def pad_batch(token_lists: list[list[int]], pad_id: int, device: torch.device):
    b = len(token_lists)
    max_len = max(len(x) for x in token_lists)
    ids = torch.full((b, max_len), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((b, max_len), dtype=torch.long, device=device)
    pos = torch.empty((b,), dtype=torch.long, device=device)
    for i, x in enumerate(token_lists):
        n = len(x)
        ids[i, :n] = torch.tensor(x, dtype=torch.long, device=device)
        mask[i, :n] = 1
        pos[i] = n - 1
    return ids, mask, pos

def projector_overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape[1] == 0 or b.shape[1] == 0:
        return 0.0
    return float((a.float().T @ b.float()).square().sum() / min(a.shape[1], b.shape[1]))

def projection(x: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    if B.shape[1] == 0:
        return torch.zeros_like(x)
    return (x.float() @ B.float()) @ B.float().T

def match_norm(x: torch.Tensor, target_norm: float, eps: float = 1e-12) -> torch.Tensor:
    n = float(x.float().norm())
    if n <= eps or target_norm <= 0:
        return torch.zeros_like(x)
    return x * (float(target_norm) / n)

def random_rotation(k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    m = torch.randn((k, k), generator=g, dtype=torch.float32)
    q, r = torch.linalg.qr(m)
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1
    return q * signs.unsqueeze(0)

def config_id(kmax: int | None, rho: float, tau_k: float) -> str:
    kid = "uncapped" if kmax is None else f"{int(kmax):03d}"
    return (
        f"kmax-{kid}"
        f"__rho-{int(round(rho * 100)):03d}"
        f"__tauk-{int(round(tau_k * 100)):03d}"
    )

def task_entry_by_name(reg: dict[str, Any], task: str) -> dict[str, Any]:
    hits = [x for x in reg["tasks"] if x["task"] == task]
    if len(hits) != 1:
        raise RuntimeError(task)
    return hits[0]

def model_layers(model_entry: dict[str, Any]) -> list[int]:
    return [int(x) for x in model_entry["selected_layers"]]

def gpu_name() -> str | None:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

def ensure_pass_manifest(path: Path) -> dict[str, Any]:
    x = load_json(path)
    if x.get("status") != "PASS":
        raise RuntimeError(f"Prerequisite not PASS: {path}")
    return x
