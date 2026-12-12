import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shapely.geometry import Polygon
from crn_data import order
S = r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions"
L = lambda n: json.load(open(S + "\\" + n + ".json", encoding="utf-8"))
gsw, gcb = L("gsw"), L("gcb")
B = [0, 25, 40, 80, 160, 250, 400, 1e9]
cnt = {}; crk = []; mv = {}
for k in gsw:
    if "/EO/" not in k: continue
    for o, o2 in zip(gsw[k], gcb[k]):
        q0 = order(np.array(o["points"], float)); s = np.sqrt(abs(Polygon(q0).area)); b = [x for x in B if x <= s][-1]
        cnt[b] = cnt.get(b, 0) + 1
        p0, p1 = Polygon(o["points"]), Polygon(o2["points"]); iou = p0.intersection(p1).area / p0.union(p1).area
        mv.setdefault(b, []).append(1 - iou)
        if o["label"] == "crack": crk.append((round(s), round(1 - iou, 4), k.split("/")[-1]))
print("test EO quads per bin", dict(sorted(cnt.items())))
print("mean 1-IoU(gsw,gcb) per bin", {b: round(float(np.mean(v)), 4) for b, v in sorted(mv.items())})
crk.sort(); print("crack n", len(crk), "sizes", [c[0] for c in crk]); print("crack 1-IoU", [c[1] for c in crk])
# train GT EO size distribution for comparison
z = np.load("crn_EO.npz"); s = np.sqrt(np.abs([Polygon(g).area for g in z["G"]])); print("train matched EO per bin", {b: int(((s >= b) & (s < B[i + 1])).sum()) for i, b in enumerate(B[:-1])})
c = z["lab"] == "crack"; print("train crack sizes pct", np.percentile(s[c], [0, 10, 50, 90, 100]).round(0))
