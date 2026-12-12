"""Pool-level check of the B1 keep ratio on test: for every LB-measured hotspot pool (file differences, IR only),
report anchor coverage, mean s0, share 'stays' (keep >= .05), and the PV-HSD logistic predictions (s0 only vs s0+keep).
Only pool-level LB precisions are used (no module-level decoding)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
SZ = sys.argv[1] if len(sys.argv) > 1 else "800"
T = json.load(open(f"b1_test_{SZ}.json", encoding="utf-8"))
L = lambda n: json.load(open(S / f"{n}.json", encoding="utf-8"))
F = {n: L(n) for n in ("g8", "g8p", "g8pw", "gsw", "gin", "gwr", "gw", "ga", "gs", "gi", "gq", "gxt", "gdp")}
def pool(a, b):  # hotspot in a, panel in b
    return [(k, i) for k in F[a] if "/IR/" in k for i, (x, y) in enumerate(zip(F[a][k], F[b][k])) if x["label"] == "hotspot" and y["label"] != "hotspot"]
P = {  # name: (members, LB precision or None)
    "g8pw removed (<98% hottest)": (pool("g8p", "g8pw"), .00),
    "gs removed (2 det yes, 4 no)": (pool("gw", "gs"), .10),
    "gi removed (hw interior)": (pool("gw", "gi"), .17),
    "g8p added (view link)": (pool("g8p", "g8"), .247),
    "gsw added (74 swap-back)": (pool("gsw", "g8pw"), .275),
    "ga removed (det .15-.25)": (pool("gw", "ga"), .33),
    "gin removed (interior peak)": (pool("gsw", "gin"), .386),
    "gwr removed (warm module)": (pool("gsw", "gwr"), .392),
    "g8 swapped in": (pool("g8", "gq"), None), "g8 swapped out": (pool("gq", "g8"), None),
    "gxt pending +273": (pool("gxt", "gsw"), None), "gdp pending +171": (pool("gdp", "gsw"), None),
}
core = set((k, i) for k in F["gsw"] if "/IR/" in k for i, o in enumerate(F["gsw"][k]) if o["label"] == "hotspot") - set(P["gin removed (interior peak)"][0]) - set(P["gwr removed (warm module)"][0])
P["gsw core (rest)"] = (sorted(core), None)
B = np.load("b1_rows.npy"); c, sh, sc, tp, ab, area, con = B.T
f0 = lambda s0: np.stack([np.log(s0), np.log(s0 / (1 - s0 + 1e-6))], 1)
f1 = lambda s0, kp: np.column_stack([f0(s0), kp, np.log(kp * s0 + 1e-3)])
m0 = LogisticRegression(max_iter=2000).fit(f0(c), tp); m1 = LogisticRegression(max_iter=2000).fit(f1(c, sh / c), tp)
rows = []
for nm, (mem, lb) in P.items():
    v = [T[k][i] for k, i in mem if T[k][i] is not None]; cov = len(v) / max(len(mem), 1)
    if not v: print(nm, len(mem), "no anchors"); continue
    A = np.array(v); s0, kp = np.clip(A[:, 0], 1e-3, .999), A[:, 1]
    p0 = m0.predict_proba(f0(s0))[:, 1].mean() * cov; p1 = m1.predict_proba(f1(s0, kp))[:, 1].mean() * cov
    print(f"{nm:30s} n {len(mem):4d} anchor {cov:.2f} s0 {s0.mean():.3f} stays {np.mean(kp >= .05):.3f} keep {kp.mean():.3f} | pred s0 {p0:.3f} s0+keep {p1:.3f} | LB {lb}")
    if lb is not None: rows.append((lb, p0, p1, np.mean(kp >= .05), s0.mean() * cov))
R = np.array(rows)
print("Spearman vs LB precision: s0-only pred", spearmanr(R[:, 0], R[:, 1])[0].round(3), "| s0+keep pred", spearmanr(R[:, 0], R[:, 2])[0].round(3),
      "| stays share", spearmanr(R[:, 0], R[:, 3])[0].round(3), "| mean s0*cov", spearmanr(R[:, 0], R[:, 4])[0].round(3))
