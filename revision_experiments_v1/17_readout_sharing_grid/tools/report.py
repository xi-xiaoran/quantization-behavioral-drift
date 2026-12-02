#!/usr/bin/env python3
"""Summarise Module 17 outputs for one stage: per-cell table + missing/failed cells. No torch needed."""
import csv
import json
import sys
from pathlib import Path

MOD = Path("/path/to/root/workspace"
           "/revision_experiments_v1/17_readout_sharing_grid")
stage = sys.argv[1]
reg = list(csv.DictReader(open(MOD / "protocol/RS17_CELL_REGISTRY_v1.tsv"), delimiter="\t"))


def out(c):
    return (MOD / stage / c["experiment"] / c["arm"] / c["protocol"] / c["perturbation"] / c["model_tag"]
            / f"layer_{c['layer']}" / "summary.json")


def f(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


lines, missing, failed, na = [], [], [], []
hdr = "cell job exp arm prot pert model L rows flips fliprate acc_fp acc_q end r16 cov16 rdl lc64 dmg64 grad gate"
lines.append(hdr.replace(" ", "\t"))
for c in reg:
    p = out(c)
    if not p.is_file():
        missing.append(c["cell"])
        continue
    s = json.loads(p.read_text())
    if "not_applicable" in s:
        na.append(c["cell"])
        continue
    if s.get("status") != "PASS":
        failed.append(c["cell"])
    pm = s.get("per_method_forward", {})
    acc = s.get("accuracy", {})
    gate = s.get("gates", {}).get("letters_reproduction")
    gtxt = (f"fp{gate['fp']['mismatch']}/q{gate['q']['mismatch']}" if gate else
            ("zp_ok" if "zero_patch_q" in s.get("gates", {}) else "-"))
    rg = s.get("readout_grad", {})
    lines.append("\t".join([c["cell"], c["job"], c["experiment"], c["arm"], c["protocol"], c["perturbation"],
                            c["model_tag"].split("_")[0] + c["model_tag"].split("_")[1][:3], c["layer"],
                            f(s.get("rows")), f(s.get("flips")), f(s.get("flip_rate")),
                            f(acc.get("fp_acc", acc.get("fp_exact"))), f(acc.get("q_acc", acc.get("q_exact"))),
                            f(s.get("endpoint_forward")), f(s.get("rank16_forward")), f(s.get("coverage16_forward")),
                            f(pm.get("readout_local")), f(pm.get("lincorr_r64", pm.get("lincorr_r16"))),
                            f(s.get("nonflip_damage", {}).get("lincorr_r64", s.get("nonflip_damage", {}).get("lincorr_r16"))),
                            "/".join(v.get("source", "?")[:2] for v in rg.values()) or "-", gtxt]))
lines.append(f"\ncells={len(reg)} done={len(reg) - len(missing) - len(na)} not_applicable={len(na)} "
             f"missing={len(missing)} failed={len(failed)}")
lines.append(f"not_applicable: {na}")
lines.append(f"missing: {missing}")
lines.append(f"failed: {failed}")
txt = "\n".join(lines)
(MOD / "logs" / f"{stage}_report.txt").write_text(txt + "\n")
print(txt)
