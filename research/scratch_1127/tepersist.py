"""Test IR with fixed links: per g8 module, blob z of the same physical module in directly linked views."""
import json, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon, Point
from scipy.spatial import cKDTree
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src"); sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp49_crack_views import link, project, read_grey, TEST
from aicup_solar.ir_blob import module_scores
g8 = json.load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\g8.json", encoding="utf-8"))
pal = json.load(open("palz.json", encoding="utf-8"))
def rc(a, b): return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
rows = []
for part in ["colour", "grey"]:
    keys = sorted(k for k in g8 if "/IR/" in k and ((k in pal) == (part == "colour")) and len(g8[k]) >= 2)
    F = {}
    for k in keys:
        bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
        P = [Polygon(o["points"]).buffer(0) for o in g8[k]]; P = [max(p.geoms, key=lambda q: q.area) if p.geom_type == "MultiPolygon" else p for p in P]
        z = np.array(pal[k]["zl"], float) if part == "colour" else np.asarray(module_scores(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), P)["z"], float)
        F[k] = dict(P=P, C=np.array([p.centroid.coords[0] for p in P]), z=z, img=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    other = defaultdict(list); nl = 0
    for ka, kb, H in link({k: F[k]["img"] for k in keys}, topk=8, min_inliers=40):
        A, B = F[ka], F[kb]; Q = np.array([project(H, c) for c in A["C"]]); d, j = cKDTree(B["C"]).query(Q)
        pitch = np.median(cKDTree(B["C"]).query(B["C"], 2)[0][:, 1])
        ok = np.array([dd < .35 * pitch and B["P"][jj].contains(Point(q)) for q, jj, dd in zip(Q, j, d)])
        if ok.sum() < 5: continue
        i_ = np.nonzero(ok)[0]
        if rc(A["z"][i_], B["z"][j[i_]]) < .3 and rc(np.arange(len(i_)), np.arange(len(i_))) and False: continue
        nl += 1
        for i in i_: other[(ka, int(i))].append((kb, int(j[i]), float(B["z"][j[i]])))
    for k in keys:
        for i, o in enumerate(g8[k]):
            rows.append(dict(part=part, k=k, i=i, hot=o["label"] == "hotspot", z=float(F[k]["z"][i]), oth=other.get((k, i), [])))
    print(part, "links", nl)
json.dump(rows, open("tepersist.json", "w"))
for part in ["colour", "grey"]:
    h = [r for r in rows if r["part"] == part and r["hot"]]
    lk = [r for r in h if r["oth"]]
    med = np.array([np.median([x[2] for x in r["oth"]]) for r in lk])
    print(f"{part}: g8 hot {len(h)} with linked view {len(lk)} | transient(median other z<1) {(med<1).sum()} | (<0.5) {(med<.5).sum()} | mid [1,2) {((med>=1)&(med<2)).sum()} | persistent(>=2) {(med>=2).sum()}")
    zt = np.array([r["z"] for r in lk]); print("   own z median: transient", np.median(zt[med<1]).round(2) if (med<1).any() else None, "persistent", np.median(zt[med>=2]).round(2))
