#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from rc_common import (
    RC, FORMAL_ROOTS, REGISTRY_PATHS, load_json, save_json, model_layers
)

def main():
    conditions = []
    models = None
    tasks = None

    for quantizer in ["gptq", "awq", "rtn"]:
        reg = load_json(REGISTRY_PATHS[quantizer])

        if models is None:
            models = [
                {
                    "model_tag": m["model_tag"],
                    "selected_layers": [int(x) for x in m["selected_layers"]],
                    "fp_snapshot": m["fp_snapshot"],
                    "choice_label_manifest": m["choice_label_manifest"],
                }
                for m in reg["models"]
            ]
            tasks = [
                {
                    "task": t["task"],
                    "data_path": t["data_path"],
                    "manifest_path": t["manifest_path"],
                }
                for t in reg["tasks"]
            ]

        for c in reg["conditions"]:
            cid = c["condition_id"]
            model_tag = c["model_tag"]
            m = next(x for x in reg["models"] if x["model_tag"] == model_tag)
            calibration = c.get("calibration_source")
            if calibration is None:
                if "__calib-" in cid:
                    calibration = cid.rsplit("__calib-", 1)[1]
                else:
                    calibration = "na"
            conditions.append({
                "quantizer": quantizer,
                "condition_id": cid,
                "model_tag": model_tag,
                "calibration_source": calibration,
                "checkpoint_dir": c.get("checkpoint_dir"),
                "formal_root": str(FORMAL_ROOTS[quantizer]),
                "registry_path": str(REGISTRY_PATHS[quantizer]),
                "selected_layers": [int(x) for x in m["selected_layers"]],
            })

    assert len(conditions) == 25, len(conditions)
    assert len({x["condition_id"] for x in conditions}) == 25
    assert len(models) == 5

    cells = []
    for c in conditions:
        for layer in c["selected_layers"]:
            cells.append({
                "quantizer": c["quantizer"],
                "condition_id": c["condition_id"],
                "model_tag": c["model_tag"],
                "calibration_source": c["calibration_source"],
                "layer": int(layer),
            })
    assert len(cells) == 75

    # Canonical B spectral targets: 5 FP (from GPTQ formal root) + all 25 Q.
    b_targets = []
    for m in models:
        b_targets.append({
            "side": "fp",
            "quantizer": "gptq",
            "target_id": f"fp__{m['model_tag']}",
            "model_tag": m["model_tag"],
            "condition_id": None,
            "collection_root": str(FORMAL_ROOTS["gptq"] / "collection" / f"fp__{m['model_tag']}"),
            "basis_root": str(FORMAL_ROOTS["gptq"] / "basis" / f"fp__{m['model_tag']}"),
            "selected_layers": m["selected_layers"],
        })
    for c in conditions:
        b_targets.append({
            "side": "q",
            "quantizer": c["quantizer"],
            "target_id": f"q__{c['condition_id']}",
            "model_tag": c["model_tag"],
            "condition_id": c["condition_id"],
            "collection_root": str(Path(c["formal_root"]) / "collection" / f"q__{c['condition_id']}"),
            "basis_root": str(Path(c["formal_root"]) / "basis" / f"q__{c['condition_id']}"),
            "selected_layers": c["selected_layers"],
        })
    assert len(b_targets) == 30

    # C collection targets: same canonical 5 FP + all 25 Q.
    c_targets = []
    for m in models:
        # representative GPTQ condition used only to load the exact FP runtime/tokenizer
        rep = next(c for c in conditions if c["quantizer"] == "gptq" and c["model_tag"] == m["model_tag"])
        c_targets.append({
            "side": "fp",
            "quantizer": "gptq",
            "target_id": f"fp__{m['model_tag']}",
            "model_tag": m["model_tag"],
            "condition_id": rep["condition_id"],
            "selected_layers": m["selected_layers"],
        })
    for c in conditions:
        c_targets.append({
            "side": "q",
            "quantizer": c["quantizer"],
            "target_id": f"q__{c['condition_id']}",
            "model_tag": c["model_tag"],
            "condition_id": c["condition_id"],
            "selected_layers": c["selected_layers"],
        })
    assert len(c_targets) == 30


    maps_root = RC / "shared/formal_maps"
    maps_root.mkdir(parents=True, exist_ok=True)
    for qz in ["gptq", "awq", "rtn"]:
        cell_idx = [i for i, x in enumerate(cells) if x["quantizer"] == qz]
        (maps_root / f"cells_{qz}.txt").write_text("\n".join(map(str, cell_idx)) + "\n")
        c_idx = [i for i, x in enumerate(c_targets) if x["quantizer"] == qz]
        (maps_root / f"C_collection_{qz}.txt").write_text("\n".join(map(str, c_idx)) + "\n")

    out = {
        "status": "FROZEN",
        "protocol_version": "reviewer_controls_v1_formal_registry_v1",
        "models": models,
        "tasks": tasks,
        "conditions": conditions,
        "condition_layer_cells": cells,
        "B_spectral_targets": b_targets,
        "C_collection_targets": c_targets,
        "counts": {
            "models": len(models),
            "conditions": len(conditions),
            "condition_layer_cells": len(cells),
            "B_spectral_targets": len(b_targets),
            "C_collection_targets": len(c_targets),
        }
    }
    save_json(RC / "shared/formal_registry_v1.json", out)
    print(json.dumps(out["counts"], indent=2))
    print("FORMAL_REGISTRY_BUILD_PASS=true")

if __name__ == "__main__":
    main()
