#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

N_SEQUENCES = 128
SEQ_LEN = 2048
TARGET_TOKENS = N_SEQUENCES * SEQ_LEN
NL = chr(10)

MODEL_REGISTRY = [
    ("qwen25_7b_instruct", "Qwen/Qwen2.5-7B-Instruct"),
    ("qwen25_14b_instruct", "Qwen/Qwen2.5-14B-Instruct"),
    ("llama31_8b_instruct", "meta-llama/Llama-3.1-8B-Instruct"),
    ("mistral7b_instruct_v03", "mistralai/Mistral-7B-Instruct-v0.3"),
    ("mistral_nemo_instruct_2407", "mistralai/Mistral-Nemo-Instruct-2407"),
]
SOURCES = ("c4_v1", "wikitext_v1")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        print(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True), file=f)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=f)


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise RuntimeError(f"{path}: blank line at {line_no}")
            rows.append(json.loads(line))
    return rows


def local_snapshot(cache_root: Path, hf_id: str):
    org, name = hf_id.split("/", 1)
    root = cache_root / "hub" / f"models--{org}--{name}" / "snapshots"
    if not root.is_dir():
        return None
    snaps = sorted(p for p in root.iterdir() if p.is_dir())
    # Prefer the most recently modified local snapshot if there are multiple;
    # record the exact commit-like directory name in the manifest.
    if not snaps:
        return None
    snaps.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return snaps[0]


def resolve_model_revision(cache_root: Path, hf_id: str):
    snap = local_snapshot(cache_root, hf_id)
    if snap is not None:
        return snap.name, str(snap), "local_snapshot"

    from huggingface_hub import HfApi
    info = HfApi().model_info(hf_id)
    if not info.sha:
        raise RuntimeError(f"Could not resolve model revision: {hf_id}")
    return str(info.sha), None, "hub_resolved"


def load_tokenizer(cache_root: Path, hf_id: str, revision: str, local_path: str | None):
    from transformers import AutoTokenizer
    if local_path is not None:
        tok = AutoTokenizer.from_pretrained(
            local_path,
            trust_remote_code=True,
            use_fast=True,
        )
    else:
        tok = AutoTokenizer.from_pretrained(
            hf_id,
            revision=revision,
            cache_dir=str(cache_root),
            trust_remote_code=True,
            use_fast=True,
        )
    return tok


def build_model_source_pack(ws: Path, cache_root: Path, model_tag: str, hf_id: str, source: str, revision: str, local_path: str | None, revision_source: str):
    source_path = ws / "data" / "calibration" / "source_raw" / source / "raw_chunks.jsonl"
    source_manifest = json.loads((source_path.parent / "manifest.json").read_text())
    source_rows = read_jsonl(source_path)
    if len(source_rows) != 256:
        raise RuntimeError(f"{source}: expected 256 raw chunks")

    out_dir = ws / "data" / "calibration" / "tokenized" / model_tag / source
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"Refusing to overwrite immutable token pack: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(cache_root, hf_id, revision, local_path)

    # Deterministic raw stream from the already-frozen source pack.
    text_stream = (NL + NL).join(row["text"] for row in source_rows)
    ids = tok.encode(text_stream, add_special_tokens=False)

    if len(ids) < TARGET_TOKENS:
        raise RuntimeError(
            f"{model_tag}/{source}: only {len(ids)} tokens available, need {TARGET_TOKENS}"
        )

    used = ids[:TARGET_TOKENS]
    seqs = [
        used[i * SEQ_LEN:(i + 1) * SEQ_LEN]
        for i in range(N_SEQUENCES)
    ]
    if len(seqs) != N_SEQUENCES or any(len(x) != SEQ_LEN for x in seqs):
        raise RuntimeError(f"{model_tag}/{source}: exact token slicing failed")

    data_path = out_dir / "tokens.jsonl"
    rows = [
        {"sequence_id": i, "input_ids": seq}
        for i, seq in enumerate(seqs)
    ]
    write_jsonl(data_path, rows)

    manifest = {
        "status": "FROZEN",
        "model_tag": model_tag,
        "hf_id": hf_id,
        "model_revision": revision,
        "model_revision_source": revision_source,
        "local_snapshot_path": local_path,
        "tokenizer_class": tok.__class__.__name__,
        "tokenizer_name_or_path": str(tok.name_or_path),
        "vocab_size": int(len(tok)),
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "source_pack": source,
        "source_raw_sha256": source_manifest["data"]["sha256"],
        "raw_tokens_available_before_truncation": int(len(ids)),
        "n_sequences": N_SEQUENCES,
        "sequence_length_tokens": SEQ_LEN,
        "exact_token_budget": TARGET_TOKENS,
        "add_special_tokens": False,
        "sampling_after_raw_pack_freeze": False,
        "selection": "first exact 262144 tokenizer IDs from deterministic concatenation of frozen source chunks",
        "sha256": sha256_file(data_path),
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--hf-cache", required=True)
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    cache_root = Path(args.hf_cache).resolve()
    out_root = ws / "data" / "calibration" / "tokenized"
    out_root.mkdir(parents=True, exist_ok=True)

    if (out_root / "TOKENIZED_CALIBRATION_FREEZE.json").exists():
        raise RuntimeError("Tokenized calibration freeze already exists; refusing overwrite")

    global_manifest = {
        "status": "PASS",
        "n_models": len(MODEL_REGISTRY),
        "sources": list(SOURCES),
        "n_sequences_each": N_SEQUENCES,
        "sequence_length_tokens": SEQ_LEN,
        "exact_token_budget_each_model_source": TARGET_TOKENS,
        "packs": {},
    }

    for model_tag, hf_id in MODEL_REGISTRY:
        revision, local_path, revision_source = resolve_model_revision(cache_root, hf_id)
        print("TOKENIZER", model_tag, hf_id, revision, revision_source, flush=True)
        global_manifest["packs"][model_tag] = {}
        for source in SOURCES:
            m = build_model_source_pack(
                ws, cache_root, model_tag, hf_id, source,
                revision, local_path, revision_source,
            )
            global_manifest["packs"][model_tag][source] = m
            print(
                model_tag, source,
                "tokens=", m["exact_token_budget"],
                "sha256=", m["sha256"],
                flush=True,
            )

    write_json(out_root / "TOKENIZED_CALIBRATION_FREEZE.json", global_manifest)

    print("=" * 140)
    print("CONFIRMATORY V1 — FIVE-MODEL TOKENIZED CALIBRATION FREEZE")
    print("packs =", len(MODEL_REGISTRY) * len(SOURCES))
    print("exact_token_budget_each =", TARGET_TOKENS)
    print("CONFIRMATORY_V1_STAGE1_TOKENIZED_CALIBRATION_FREEZE_PASS=true")


if __name__ == "__main__":
    main()
