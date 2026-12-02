#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path
from typing import Iterable

N_CHUNKS = 256
CHUNK_CHARS = 16384
TARGET_CHARS = N_CHUNKS * CHUNK_CHARS
SEED = 4242

NL = chr(10)
CR = chr(13)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        print(
            json.dumps(
                obj,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            ),
            file=f,
        )


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))

    # Normalize CRLF / CR without relying on escaped newline literals.
    text = text.replace(CR + NL, NL).replace(CR, NL)

    lines = [
        line.rstrip()
        for line in text.split(NL)
    ]

    return NL.join(lines).strip()


def emit_exact_chunks(
    texts: Iterable[str],
    output_path: Path,
    source_tag: str,
):
    buffer = ""
    chunks = []
    source_units_consumed = 0

    for raw in texts:
        text = normalize_text(raw)

        if not text:
            continue

        source_units_consumed += 1

        if buffer:
            buffer += NL + NL

        buffer += text

        while (
            len(buffer) >= CHUNK_CHARS
            and len(chunks) < N_CHUNKS
        ):
            chunk = buffer[:CHUNK_CHARS]
            buffer = buffer[CHUNK_CHARS:]

            if len(chunk) != CHUNK_CHARS:
                raise AssertionError(
                    f"bad chunk length: {len(chunk)}"
                )

            chunks.append(chunk)

        if len(chunks) == N_CHUNKS:
            break

    if len(chunks) != N_CHUNKS:
        raise RuntimeError(
            f"{source_tag}: insufficient text; "
            f"produced {len(chunks)}/{N_CHUNKS} chunks"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # IMPORTANT:
    # print() supplies the real record newline.
    # Embedded newlines in text are JSON escaped automatically.
    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        for chunk_id, chunk in enumerate(chunks):
            print(
                json.dumps(
                    {
                        "chunk_id": chunk_id,
                        "text": chunk,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                file=f,
            )

    exact_chars = sum(
        len(chunk)
        for chunk in chunks
    )

    if exact_chars != TARGET_CHARS:
        raise RuntimeError(
            f"{source_tag}: exact char budget mismatch "
            f"{exact_chars} != {TARGET_CHARS}"
        )

    return {
        "source": source_tag,
        "n_chunks": N_CHUNKS,
        "chunk_chars": CHUNK_CHARS,
        "exact_raw_char_budget": exact_chars,
        "source_units_consumed": source_units_consumed,
        "sha256": sha256_file(output_path),
    }


def iter_c4():
    from datasets import load_dataset

    dataset = load_dataset(
        "allenai/c4",
        "en",
        split="train",
        streaming=True,
    )

    dataset = dataset.shuffle(
        seed=SEED,
        buffer_size=10000,
    )

    for row in dataset:
        yield row["text"]


def iter_wikitext_documents():
    from datasets import load_dataset

    dataset = load_dataset(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1",
        split="train",
    )

    documents = []
    current = []

    for row in dataset:
        text = str(row["text"])

        if not text.strip():
            if current:
                documents.append(
                    NL.join(current)
                )
                current = []
        else:
            current.append(
                text.rstrip(CR + NL)
            )

    if current:
        documents.append(
            NL.join(current)
        )

    rng = random.Random(SEED)
    rng.shuffle(documents)

    for document in documents:
        yield document


def build_pack(
    root: Path,
    tag: str,
    iterator_factory,
):
    pack_dir = root / tag

    if pack_dir.exists() and any(pack_dir.iterdir()):
        raise RuntimeError(
            "Refusing to overwrite non-empty immutable pack: "
            f"{pack_dir}"
        )

    pack_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_path = (
        pack_dir
        / "raw_chunks.jsonl"
    )

    stats = emit_exact_chunks(
        iterator_factory(),
        data_path,
        tag,
    )

    if tag == "c4_v1":
        hf_source = {
            "dataset": "allenai/c4",
            "config": "en",
            "split": "train",
            "streaming": True,
        }

        sampling = (
            "streaming shuffle("
            "seed=4242, buffer_size=10000)"
        )

    elif tag == "wikitext_v1":
        hf_source = {
            "dataset": "Salesforce/wikitext",
            "config": "wikitext-103-raw-v1",
            "split": "train",
            "streaming": False,
        }

        sampling = (
            "reconstruct blank-line-separated documents; "
            "shuffle whole documents with Random(4242)"
        )

    else:
        raise ValueError(tag)

    manifest = {
        "status": "FROZEN",
        "pack_version": tag,
        "seed": SEED,
        "normalization": (
            "Unicode NFC; "
            "CRLF/CR normalized to LF; "
            "trailing line whitespace stripped; "
            "source units separated by two LF"
        ),
        "construction": {
            "n_chunks": N_CHUNKS,
            "chunk_chars": CHUNK_CHARS,
            "target_chars": TARGET_CHARS,
        },
        "data": stats,
        "later_tokenization_contract": {
            "sampling_from_raw_pack": False,
            "n_sequences": 128,
            "sequence_length_tokens": 2048,
            "exact_token_budget": 262144,
            "per_model_tokenizer": True,
            "tokenized_pack_is_derived_once_then_frozen": True,
        },
        "hf_source": hf_source,
        "sampling": sampling,
    }

    write_json(
        pack_dir / "manifest.json",
        manifest,
    )

    return manifest


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workspace",
        required=True,
    )

    args = parser.parse_args()

    workspace = Path(
        args.workspace
    ).resolve()

    root = (
        workspace
        / "data"
        / "calibration"
        / "source_raw"
    )

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    results["c4_v1"] = build_pack(
        root,
        "c4_v1",
        iter_c4,
    )

    results["wikitext_v1"] = build_pack(
        root,
        "wikitext_v1",
        iter_wikitext_documents,
    )

    c4_chars = (
        results["c4_v1"]
        ["data"]
        ["exact_raw_char_budget"]
    )

    wiki_chars = (
        results["wikitext_v1"]
        ["data"]
        ["exact_raw_char_budget"]
    )

    if not (
        c4_chars
        == wiki_chars
        == TARGET_CHARS
    ):
        raise RuntimeError(
            "calibration raw-budget mismatch: "
            f"c4={c4_chars}, "
            f"wiki={wiki_chars}, "
            f"target={TARGET_CHARS}"
        )

    freeze = {
        "status": "PASS",
        "packs": [
            "c4_v1",
            "wikitext_v1",
        ],
        "exact_raw_chars_each": TARGET_CHARS,
        "same_raw_char_budget": True,
        "token_budget_will_be_exactly_matched_per_model": True,
        "manifests": results,
    }

    write_json(
        root
        / "CALIBRATION_SOURCE_FREEZE.json",
        freeze,
    )

    print("=" * 120)

    print(
        "CONFIRMATORY V1 "
        "CALIBRATION SOURCE FREEZE"
    )

    for tag in (
        "c4_v1",
        "wikitext_v1",
    ):
        stats = (
            results[tag]["data"]
        )

        print(
            tag,
            "chunks=",
            stats["n_chunks"],
            "chars=",
            stats["exact_raw_char_budget"],
            "sha256=",
            stats["sha256"],
        )

    print(
        "CONFIRMATORY_V1_"
        "CALIBRATION_SOURCE_FREEZE_PASS=true"
    )


if __name__ == "__main__":
    main()
