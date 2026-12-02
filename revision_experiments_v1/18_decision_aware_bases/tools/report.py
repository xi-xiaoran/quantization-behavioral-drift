#!/usr/bin/env python3
"""Summarise Module 18 outputs for one stage (no torch needed)."""
import csv, json, sys
from pathlib import Path
MOD = Path("/path/to/root/workspace/revision_experiments_v1/18_decision_aware_bases")
stage = sys.argv[1]
reg = list(csv.DictReader(open(MOD / "protocol/RS18_CELL_REGISTRY_v1.tsv"), delimiter="\t"))
def f(x): return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
lines, missing, failed, na = ["cell\tjob\texp\tarm\tpert\tmodel\trows\tflips\tpca_end\tpca16\tg16\td16\tg_full\td_full\tPR_axes\tgrad"], [], [], []
for c in reg:
    p = MOD / stage / c["experiment"] / c["arm"] / c["perturbation"] / c["model_tag"] / f"layer_{c['layer']}" / "summary.json"
    if not p.is_file():
        missing.append(c["cell"]); continue
    s = json.loads(p.read_text())
    if "not_applicable" in s:
        na.append(c["cell"]); continue
    if s.get("status") != "PASS":
        failed.append(c["cell"])
    pm = s.get("per_method_forward", {}); g = s.get("geometry", {}).get("fp_axes_all", {}); rg = s.get("readout_grad", {})
    lines.append("\t".join([c["cell"], c["job"], c["experiment"], c["arm"], c["perturbation"], c["model_tag"][:12], f(s.get("rows")), f(s.get("flips")),
                            f(pm.get("pca_endpoint")), f(s.get("pca_coverage16")), f(s.get("g_coverage16")), f(s.get("d_coverage16")),
                            f(pm.get("g_full")), f(pm.get("d_full")), f(g.get("participation_ratio")),
                            "/".join(v.get("source", "?")[:2] for v in rg.values()) or "-"]))
lines.append(f"\ncells={len(reg)} done={len(reg) - len(missing) - len(na)} not_applicable={len(na)} missing={len(missing)} failed={len(failed)}")
lines += [f"not_applicable: {na}", f"missing: {missing}", f"failed: {failed}"]
txt = "\n".join(lines); (MOD / "logs" / f"{stage}_report.txt").write_text(txt + "\n"); print(txt)
