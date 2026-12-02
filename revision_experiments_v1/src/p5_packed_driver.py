#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/path/to/root")
WS = ROOT / "workspace"
NEW = WS / "revision_experiments_v1"
P5 = NEW / "01_p5_alt_folds"

REG = P5 / "packed_execution/P5_PACKED_REGISTRY.tsv"
STATUS = P5 / "packed_execution/status"

LEGACY_ROUTER = NEW / "src/revision_basis_admission.sbatch"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pack(pack_id: int):
    with REG.open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    hits = [r for r in rows if int(r["pack_id"]) == pack_id]

    if len(hits) != 1:
        raise RuntimeError(
            f"pack lookup failed: pack_id={pack_id}, hits={len(hits)}"
        )

    row = hits[0]
    ids = [int(x) for x in row["member_array_ids"].split(",")]

    if len(ids) != 6 or len(set(ids)) != 6:
        raise RuntimeError(f"invalid member ids: {ids}")

    for x in ids:
        if 150 <= x <= 224 or 375 <= x <= 449:
            raise RuntimeError(
                f"dropped seed-4245 id entered pack: {x}"
            )

    return row, ids


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--pack-id",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--preflight",
        action="store_true",
    )

    ap.add_argument(
        "--only-member-id",
        type=int,
        default=None,
        help="Admission-only mode: execute exactly one member of the pack.",
    )

    args = ap.parse_args()

    if not REG.is_file():
        raise RuntimeError(f"registry missing: {REG}")

    if not LEGACY_ROUTER.is_file():
        raise RuntimeError(f"legacy router missing: {LEGACY_ROUTER}")

    row, all_ids = load_pack(args.pack_id)

    run_ids = list(all_ids)

    partial = args.only_member_id is not None

    if partial:
        if args.only_member_id not in all_ids:
            raise RuntimeError(
                f"member {args.only_member_id} not in "
                f"pack {args.pack_id}: {all_ids}"
            )
        run_ids = [args.only_member_id]

    print(
        json.dumps(
            {
                "event": "P5_PACK_BEGIN",
                "pack_id": args.pack_id,
                "regime": row["regime"],
                "quantizer": row["quantizer"],
                "condition_id": row["condition_id"],
                "model_tag": row["model_tag"],
                "seeds": row["seeds"],
                "layers": row["layers"],
                "all_member_array_ids": all_ids,
                "execution_member_array_ids": run_ids,
                "partial_admission": partial,
            },
            sort_keys=True,
        ),
        flush=True,
    )

    if args.preflight:
        print("P5_PACK_PREFLIGHT_PASS=true", flush=True)
        return

    completed = []

    for position, array_id in enumerate(run_ids, start=1):

        print(
            json.dumps(
                {
                    "event": "P5_PACK_MEMBER_BEGIN",
                    "pack_id": args.pack_id,
                    "position": position,
                    "array_id": array_id,
                },
                sort_keys=True,
            ),
            flush=True,
        )

        env = os.environ.copy()

        # Inner admitted worker must see original 0..449 scientific ID.
        env["SLURM_ARRAY_TASK_ID"] = str(array_id)
        env["REV_MODULE"] = "p5"

        subprocess.run(
            ["bash", str(LEGACY_ROUTER)],
            env=env,
            check=True,
        )

        completed.append(array_id)

        print(
            json.dumps(
                {
                    "event": "P5_PACK_MEMBER_PASS",
                    "pack_id": args.pack_id,
                    "array_id": array_id,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    result = {
        "status": "PASS",
        "pack_id": args.pack_id,
        "regime": row["regime"],
        "condition_id": row["condition_id"],
        "all_member_array_ids": all_ids,
        "executed_member_array_ids": run_ids,
        "partial_admission": partial,
        "packed_registry_sha256": sha256(REG),
        "driver_sha256": sha256(Path(__file__).resolve()),
        "legacy_router_sha256": sha256(LEGACY_ROUTER),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }

    if partial:
        result["artifact"] = "P5_PACK_PARTIAL_ADMISSION_v1"
        out = (
            STATUS /
            f"admission_pack_{args.pack_id:02d}"
            f"_member_{run_ids[0]}.json"
        )
        pass_token = "P5_PACK_PARTIAL_ADMISSION_PASS=true"
    else:
        if len(completed) != 6:
            raise RuntimeError(
                f"formal pack incomplete: {completed}"
            )

        result["artifact"] = "P5_PACK_EXECUTION_STATUS_v1"
        out = STATUS / f"pack_{args.pack_id:02d}.json"
        pass_token = "P5_PACK_EXECUTION_PASS=true"

    atomic_json(out, result)

    print(
        f"{pass_token} pack={args.pack_id}",
        flush=True,
    )


if __name__ == "__main__":
    main()
