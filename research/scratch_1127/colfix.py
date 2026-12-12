"""Shift-correct colour IR view links: try grid shifts (m*u + n*v, m,n in -2..2) of the projected centroids and keep the
one with the best rank-correlation of blob z over matched modules. Then per a15 colour hotspot, collect support from
corrected views."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
from scipy.spatial import cKDTree
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp49_crack_views import link, project, module_at, read_grey, TEST
S = Path(__file__).parent
pz = json.load(open(S / "palz.json"))
a15 = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json").read_text(encoding="utf-8"))
keys = sorted(pz)
polys = {k: [Polygon(o["points"]).buffer(0) for o in a15[k]] for k in keys}
cent = {k: np.array([p.centroid.coords[0] for p in polys[k]]) for k in keys}
def gridvec(c):
    d, j = cKDTree(c).query(c, 5); V = (c[j[:, 1:]] - c[:, None]).reshape(-1, 2)
    ang = np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 180
    h = V[(ang < 30) | (ang > 150)]; h = h * np.sign(h[:, :1] + 1e-9)
    v = V[(ang > 60) & (ang < 120)]; v = v * np.sign(v[:, 1:] + 1e-9)
    return np.median(h, 0), np.median(v, 0)
GV = {k: gridvec(cent[k]) for k in keys}
def rc(a, b): return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
links = link({k: read_grey(TEST / k) for k in keys})
res = []
for ka, kb, H in links:
    P = np.array([project(H, c) for c in cent[ka]]); u, v = GV[kb]; tree = cKDTree(cent[kb]); pitch = min(np.linalg.norm(u), np.linalg.norm(v))
    cands = []
    for m in range(-2, 3):
        for n in range(-2, 3):
            Q = P + m * u + n * v
            ok = (Q[:, 0] >= 0) & (Q[:, 0] < 640) & (Q[:, 1] >= 0) & (Q[:, 1] < 512)
            d, j = tree.query(Q); ok &= d < .35 * pitch
            if ok.sum() < 8: continue
            i_ = np.nonzero(ok)[0]
            r = rc(np.array(pz[ka]["zl"])[i_], np.array(pz[kb]["zl"])[j[i_]])
            rm = rc(np.array(pz[ka]["med"])[i_], np.array(pz[kb]["med"])[j[i_]])
            cands.append((r, m, n, list(zip(i_.tolist(), j[i_].tolist())), rm))
    if not cands: continue
    cands.sort(key=lambda x: -x[0])
    best = cands[0]; second = cands[1][0] if len(cands) > 1 else -1
    medrank = sorted([c[4] for c in cands], reverse=True).index(best[4])
    medbest = max(cands, key=lambda c: c[4])
    res.append(dict(a=ka, b=kb, r=best[0], m=best[1], n=best[2], margin=best[0] - second, pairs=best[3], rm=best[4], medrank=medrank,
                    ncand=len(cands), med_m=medbest[1], med_n=medbest[2], med_r=medbest[4], H=np.asarray(H).tolist()))
json.dump(res, open(S / "colfix.json", "w"))
good = [x for x in res if x["r"] >= .5 and x["margin"] >= .15]
print("links", len(res), "good after shift", len(good), "shift (0,0) among good", sum(x["m"] == 0 and x["n"] == 0 for x in good),
      "frames covered", len({x["a"] for x in good}))
st = Counter(); sup = {}
for x in good:
    za = np.array(pz[x["a"]]["zl"]); zb = np.array(pz[x["b"]]["zl"])
    for i, j in x["pairs"]:
        ha = pz[x["a"]]["lab"][i] == "hotspot"; hb = pz[x["b"]]["lab"][j] == "hotspot"
        if za[i] >= 6: st["strong"] += 1; st["strong_seen"] += zb[j] >= 4
        if ha: sup.setdefault((x["a"], i), []).append((hb, float(zb[j])))
print("med-corr rank of z-chosen shift among good (0=best):", Counter(min(x["medrank"], 3) for x in good), "ncand median", np.median([x["ncand"] for x in good]))
print("med-chosen shift == z-chosen shift among good:", sum((x["m"], x["n"]) == (x["med_m"], x["med_n"]) for x in good), "/", len(good))
allr = [x for x in res if x["med_r"] >= .6]
print("links whose med-best shift has med r>=.6:", len(allr), "of which z agrees r>=.5:", sum((x["m"], x["n"]) == (x["med_m"], x["med_n"]) and x["r"] >= .5 for x in allr))
print("strong z>=6 re-seen z>=4:", st["strong_seen"], "/", st["strong"])
n_sup = Counter()
for key, L in sup.items():
    anyhot = any(h for h, _ in L); maxz = max(z for _, z in L)
    n_sup["a15hot with good view"] += 1
    n_sup["other view also a15 hot"] += anyhot
    n_sup["unsupported (no hot, maxz<2)"] += (not anyhot and maxz < 2)
print(dict(n_sup))
