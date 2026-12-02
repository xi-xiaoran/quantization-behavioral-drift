#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

N_CHUNKS = 256
CHUNK_CHARS = 16384
TARGET_CHARS = (
    N_CHUNKS
    * CHUNK_CHARS
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1 << 20),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def load_json(path: Path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def audit_jsonl(
    path: Path,
    manifest,
):
    if not path.is_file():
        raise FileNotFoundError(path)

    rows = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        for line_number, line in enumerate(
            f,
            start=1,
        ):
            if not line.strip():
                raise RuntimeError(
                    f"{path}: blank line "
                    f"at {line_number}"
                )

            try:
                row = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"{path}: invalid JSONL "
                    f"at line {line_number}"
                ) from exc

            rows.append(row)

    if len(rows) != N_CHUNKS:
        raise RuntimeError(
            f"{path}: expected "
            f"{N_CHUNKS} records, "
            f"got {len(rows)}"
        )

    expected_ids = list(
        range(N_CHUNKS)
    )

    actual_ids = [
        row.get("chunk_id")
        for row in rows
    ]

    if actual_ids != expected_ids:
        raise RuntimeError(
            f"{path}: chunk_id sequence invalid"
        )

    lengths = [
        len(row.get("text", ""))
        for row in rows
    ]

    if any(
        length != CHUNK_CHARS
        for length in lengths
    ):
        bad = [
            (i, length)
            for i, length
            in enumerate(lengths)
            if length != CHUNK_CHARS
        ][:10]

        raise RuntimeError(
            f"{path}: invalid chunk lengths: "
            f"{bad}"
        )

    total_chars = sum(lengths)

    if total_chars != TARGET_CHARS:
        raise RuntimeError(
            f"{path}: char budget "
            f"{total_chars} != "
            f"{TARGET_CHARS}"
        )

    actual_hash = sha256_file(path)

    expected_hash = (
        manifest["data"]["sha256"]
    )

    if actual_hash != expected_hash:
        raise RuntimeError(
            f"{path}: hash mismatch "
            f"{actual_hash} != "
            f"{expected_hash}"
        )

    if (
        manifest["data"]
        ["exact_raw_char_budget"]
        != TARGET_CHARS
    ):
        raise RuntimeError(
            f"{path}: manifest char "
            "budget invalid"
        )

    return {
        "rows": len(rows),
        "chars": total_chars,
        "sha256": actual_hash,
    }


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

    protocol_path = (
        workspace
        / "protocol"
        / "frozen_protocol.json"
    )

    bootstrap_path = (
        workspace
        / "manifests"
        / "workspace_bootstrap.json"
    )

    root = (
        workspace
        / "data"
        / "calibration"
        / "source_raw"
    )

    freeze_path = (
        root
        / "CALIBRATION_SOURCE_FREEZE.json"
    )

    for path in (
        protocol_path,
        bootstrap_path,
        freeze_path,
    ):
        if (
            not path.is_file()
            or path.stat().st_size == 0
        ):
            raise FileNotFoundError(path)

    protocol = load_json(
        protocol_path
    )

    freeze = load_json(
        freeze_path
    )

    if freeze.get("status") != "PASS":
        raise RuntimeError(
            "freeze summary status != PASS"
        )

    if (
        freeze.get(
            "same_raw_char_budget"
        )
        is not True
    ):
        raise RuntimeError(
            "same_raw_char_budget != true"
        )

    if (
        freeze.get(
            "exact_raw_chars_each"
        )
        != TARGET_CHARS
    ):
        raise RuntimeError(
            "freeze exact_raw_chars_each "
            "invalid"
        )

    legacy = (
        protocol
        ["legacy_reuse_policy"]
    )

    forbidden = (
        "discovery_quantized_checkpoints_allowed",
        "discovery_evaluations_allowed",
        "discovery_hidden_states_allowed",
        "discovery_crossfit_bases_allowed",
        "discovery_intervention_outputs_allowed",
        "discovery_summary_statistics_allowed",
    )

    for key in forbidden:
        if legacy.get(key) is not False:
            raise RuntimeError(
                f"legacy policy violation: {key}"
            )

    if (
        legacy.get(
            "original_fp_model_snapshots_allowed"
        )
        is not True
    ):
        raise RuntimeError(
            "original FP reuse policy invalid"
        )

    audits = {}

    for tag in (
        "c4_v1",
        "wikitext_v1",
    ):
        manifest_path = (
            root
            / tag
            / "manifest.json"
        )

        data_path = (
            root
            / tag
            / "raw_chunks.jsonl"
        )

        manifest = load_json(
            manifest_path
        )

        if (
            manifest.get("status")
            != "FROZEN"
        ):
            raise RuntimeError(
                f"{tag}: manifest not FROZEN"
            )

        audits[tag] = audit_jsonl(
            data_path,
            manifest,
        )

    if (
        audits["c4_v1"]["chars"]
        !=
        audits["wikitext_v1"]["chars"]
    ):
        raise RuntimeError(
            "C4/WikiText char budgets differ"
        )

    print("=" * 120)

    print(
        "CONFIRMATORY GENERALIZATION V1 "
        "— STAGE 0 FINAL AUDIT"
    )

    print(
        "workspace =",
        workspace,
    )

    for tag, stats in audits.items():
        print(
            tag,
            "records=",
            stats["rows"],
            "chars=",
            stats["chars"],
            "sha256=",
            stats["sha256"],
        )

    print(
        "legacy_result_reuse = false"
    )

    print(
        "original_fp_model_reuse_only = true"
    )

    print(
        "jsonl_record_integrity = true"
    )

    print(
        "matched_raw_char_budget = true"
    )

    print(
        "SCIENTIFIC_VERDICT = "
        "STAGE0_ISOLATED_INPUT_LAYER_FROZEN"
    )

    print(
        "CONFIRMATORY_V1_STAGE0_AUDIT_PASS=true"
    )


if __name__ == "__main__":
    main()
