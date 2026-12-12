"""OOF simulation: replace each predicted quad's SHAPE by the median canonical shape of its k nearest similar neighbours
(same frame), keep its centroid.  Score solar_panel TIoU F1 (official global sums) before/after."""
import json, sys, collections
from pathlib import Path
import numpy as np, shapely, shapely.wkb
from shapely.geometry import Polygon
from scipy.spatial import cKDTree
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src"))
from aicup_solar.official_scoring import class_image
from aicup_solar.official_data import polygon
O = lambda p: type("O", (), {"polygon": p})()
def canon(p):
    c = p.mean(0); q = p - c; return c, q[np.argsort(np.arctan2(q[:, 1], q[:, 0]))]
def smooth(polys, K, tol, w_self=0.0):
    out = list(polys); idx = [j for j, p in enumerate(polys) if len(p.exterior.coords) == 5 and p.area > 0]
    if len(idx) < 3: return out, 0
    C, Q, L = [], [], []
    for j in idx:
        c, q = canon(np.array(polys[j].exterior.coords)[:4]); C.append(c); Q.append(q); L.append(np.sqrt(polys[j].area))
    C, Q, L = np.array(C), np.array(Q), np.array(L); t = cKDTree(C); nchg = 0
    for a, j in enumerate(idx):
        dd, nn = t.query(C[a], min(K + 1, len(idx)))
        nn = [b for b, dist in zip(np.atleast_1d(nn), np.atleast_1d(dd)) if dist < 3 * L[a] and np.abs(Q[b] - Q[a]).max() < tol * L[a]]
        if len(nn) < 3: continue
        m = np.median(Q[nn], axis=0); m = (1 - w_self) * m + w_self * Q[a]
        p = Polygon(C[a] + m)
        if p.is_valid and p.area > 0: out[j] = p; nchg += 1
    return out, nchg
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
cfgs = [(8, .15), (8, .25), (16, .25), (4, .25)]
acc = collections.defaultdict(lambda: collections.defaultdict(float))
for s in d:
    mod = s["metadata"]["modality"]
    gt = [polygon(sh["points"]) for sh in json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"] if sh["label"] == "solar_panel"]
    pr = [shapely.wkb.loads(bytes.fromhex(o["wkb"])) for o in s["instances"] if o["label"] == "solar_panel"]
    G = [O(g) for g in gt]
    r = class_image(G, [O(p) for p in pr]); a = acc[(mod, "base")]
    a["G"] += len(gt); a["P"] += len(pr); a["R"] += r["recall"].sum(); a["S"] += r["precision"].sum()
    for K, tol in cfgs:
        p2, n = smooth(pr, K, tol); r2 = class_image(G, [O(p) for p in p2]); a = acc[(mod, f"K{K} tol{tol}")]
        a["G"] += len(gt); a["P"] += len(p2); a["R"] += r2["recall"].sum(); a["S"] += r2["precision"].sum(); a["chg"] += n
f1 = lambda a: 2 * (a["R"] / a["G"]) * (a["S"] / a["P"]) / (a["R"] / a["G"] + a["S"] / a["P"])
for key in sorted(acc): a = acc[key]; print(key, f"F1 {f1(a):.4f}  R {a['R'] / a['G']:.4f}  P {a['S'] / a['P']:.4f}  changed {int(a['chg'])}")
