"""Compares freshly generated tables and statistics with the copies in expected/."""
import glob, json, os, sys
import data
EXP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected")
bad = 0
for p in sorted(glob.glob(EXP + "/tables/*.tex")):
    q = data.TAB + os.path.basename(p)
    if not os.path.exists(q) or open(p).read() != open(q).read():
        print("DIFFERENT TABLE", os.path.basename(p)); bad += 1
def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return sum(diff(a.get(k), b.get(k), path + "/" + str(k)) for k in set(a) | set(b))
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return sum(diff(x, y, path + f"/{i}") for i, (x, y) in enumerate(zip(a, b)))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        ok = abs(a - b) <= 1e-9 * max(1.0, abs(a)) or (a != a and b != b)
    else:
        ok = a == b
    if not ok:
        print("DIFFERENT VALUE", path, a, b)
    return 0 if ok else 1
for p in sorted(glob.glob(EXP + "/stats/*.json")):
    bad += diff(json.load(open(p)), json.load(open(data.STAT + os.path.basename(p))), os.path.basename(p))
print("tables:", len(glob.glob(EXP + "/tables/*.tex")), "stat files:", len(glob.glob(EXP + "/stats/*.json")), "differences:", bad)
sys.exit(1 if bad else 0)
