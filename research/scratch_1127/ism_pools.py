"""Pool-level check of the ISM hot-like score on test colour IR against LB-measured pool precisions (no module decoding)."""
import json
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
T = json.load(open("test_ism.json")); HOT = [1, 2, 3, 4, 5]
L = lambda n: json.load(open(S / f"{n}.json", encoding="utf-8"))
F = {n: L(n) for n in ("g8", "g8p", "g8pw", "gsw", "gin", "gwr", "gw", "ga", "gs", "gi", "gq", "gxt", "gdp")}
def pool(a, b):
    return [(k, i) for k in F[a] if k in T for i, (x, y) in enumerate(zip(F[a][k], F[b][k])) if x["label"] == "hotspot" and y["label"] != "hotspot"]
P = {"g8pw removed (<98% hottest)": (pool("g8p", "g8pw"), .00), "gs removed (2 det yes, 4 no)": (pool("gw", "gs"), .10),
     "gi removed (hw interior)": (pool("gw", "gi"), .17), "g8p added (view link)": (pool("g8p", "g8"), .247),
     "gsw added (74 swap-back)": (pool("gsw", "g8pw"), .275), "ga removed (det .15-.25)": (pool("gw", "ga"), .33),
     "gin removed (interior peak)": (pool("gsw", "gin"), .386), "gwr removed (warm module)": (pool("gsw", "gwr"), .392),
     "gxt pending +273": (pool("gxt", "gsw"), None), "gdp pending +171": (pool("gdp", "gsw"), None)}
core = set((k, i) for k in F["gsw"] if k in T for i, o in enumerate(F["gsw"][k]) if o["label"] == "hotspot") - set(P["gin removed (interior peak)"][0]) - set(P["gwr removed (warm module)"][0])
P["gsw core (rest)"] = (sorted(core), None)
allnon = [(k, i) for k in F["gsw"] if k in T for i, o in enumerate(F["gsw"][k]) if o["label"] != "hotspot"]
P["all colour non-hot"] = (allnon, None)
rows = []
for nm, (mem, lb) in P.items():
    v = np.array([sum(T[k][i][c] for c in HOT) for k, i in mem if i < len(T[k])])
    if not len(v): print(nm, "empty"); continue
    print(f"{nm:30s} n {len(v):5d} hotlike mean {v.mean():.3f} share>=.9 {np.mean(v >= .9):.3f} share>=.7 {np.mean(v >= .7):.3f} | LB {lb}")
    if lb is not None: rows.append((lb, v.mean(), np.mean(v >= .9)))
R = np.array(rows); print("Spearman LB precision vs mean", spearmanr(R[:, 0], R[:, 1])[0].round(3), "vs share>=.9", spearmanr(R[:, 0], R[:, 2])[0].round(3))
