"""Loaders for the released per-row intervention outcomes (no pickles, no absolute paths)."""
import glob, json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(os.environ.get("RR_OUT", ROOT / "analysis" / "out"))
TAB = str(OUT / "tables") + "/"
FIG = str(OUT / "figures") + "/"
STAT = str(OUT / "stats") + "/"
for _d in (TAB, FIG, STAT):
    os.makedirs(_d, exist_ok=True)


def _intkeys(d):
    """JSON turns integer dict keys (fold indices) into strings; turn them back."""
    if isinstance(d, dict):
        return {(int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k): _intkeys(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_intkeys(v) for v in d]
    return d


def _load_cells(sub):
    cells = []
    for p in sorted(glob.glob(str(RES / sub / "cells" / "*.npz"))):
        z = np.load(p, allow_pickle=False)
        c = _intkeys(json.loads(str(z["__meta__"])))
        spectra = c.get("spectra")
        for k in z.files:
            if k == "__meta__":
                continue
            if k.startswith("spectra_"):
                _, fold, name = k.split("_", 2)
                spectra[int(fold)][name] = z[k]
            elif k in ("golds", "targets", "row_ids"):
                c[k] = z[k].tolist()
            else:
                c[k] = z[k]
        cells.append(c)
    return cells


def label_cells():
    """202 cells of the label, digit and open-vocabulary study (one-way and reverse outcomes per changed row)."""
    return _load_cells("label_study")


def dab_cells():
    """212 cells of the decision-aware-basis study."""
    return _load_cells("decision_aware_bases")


def gates():
    """Reproduction checks of the lettered condition (one per unit)."""
    S = json.load(open(RES / "label_study" / "cell_summaries.json"))
    return [s for s in S if s.get("experiment") == "GATE"]


def broad():
    """Row-level outcomes of the 25-condition broader evaluation."""
    import pandas as pd
    return pd.concat([pd.read_parquet(RES / "broader_evaluation" / f"rows_{r}.parquet")
                      for r in ("fixed_choice", "open_vocab")], ignore_index=True)
