"""Test IR (colour + grey): view links with the fixed wp49 link, physical module tracks on g8 polygons,
and how g8 hotspots distribute inside tracks."""
import json, sys
from collections import defaultdict, Counter
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon, Point
from scipy.spatial import cKDTree
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp49_crack_views import link, project, read_grey, TEST
from wp37_warm_module import temperature_index
S = Path(__file__).parent
g8 = json.load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\g8.json", encoding="utf-8"))
pal = json.load(open(S / "palz.json", encoding="utf-8")); curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
part = sys.argv[1]
keys = sorted(k for k in g8 if "/IR/" in k and ((k in pal) == (part == "colour")))
F = {}
for k in keys:
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    t = temperature_index(bgr, curve).astype(np.uint8) if part == "colour" else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    P = [Polygon(o["points"]).buffer(0) for o in g8[k]]; P = [max(p.geoms, key=lambda q: q.area) if p.geom_type == "MultiPolygon" else p for p in P]
    med = []
    for p in P:
        m = np.zeros(t.shape, np.uint8); cv2.fillPoly(m, [np.int32(np.asarray(p.exterior.coords))], 1); med.append(float(np.median(t[m > 0])) if m.any() else 0.)
    F[k] = dict(P=P, C=np.array([p.centroid.coords[0] for p in P]) if P else np.zeros((0, 2)), med=med, hot=[o["label"] == "hotspot" for o in g8[k]],
                img=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
def rc(a, b): return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
L = link({k: F[k]["img"] for k in keys if len(F[k]["P"]) >= 2}, topk=8, min_inliers=40)
parent = {}
def find(x):
    while parent.setdefault(x, x) != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
q = []; st = Counter()
for ka, kb, H in L:
    if ka > kb: continue
    A, B = F[ka], F[kb]
    Q = np.array([project(H, c) for c in A["C"]]); d, j = cKDTree(B["C"]).query(Q)
    pitch = np.median(cKDTree(B["C"]).query(B["C"], 2)[0][:, 1])
    ok = (d < .35 * pitch) & np.array([B["P"][jj].contains(Point(p)) for p, jj in zip(Q, j)])
    if ok.sum() < 5: st["few"] += 1; continue
    i_ = np.nonzero(ok)[0]; r = rc(np.array(A["med"])[i_], np.array(B["med"])[j[i_]])
    ha, hb = np.array(A["hot"])[i_], np.array(B["hot"])[j[i_]]
    q.append(dict(a=ka, b=kb, n=int(ok.sum()), r=r, jac=float((ha & hb).sum() / max((ha | hb).sum(), 1))))
    if r < .6: st["lowcorr"] += 1; continue
    st["used"] += 1
    for i in i_: parent[find((ka, int(i)))] = find((kb, int(j[i])))
r = np.array([x["r"] for x in q]); print(part, "frames", len(keys), "links", st, "rank-corr pct", np.percentile(r, [10, 25, 50, 75, 90]).round(2))
for lo, hi in [(-1, .3), (.3, .6), (.6, .8), (.8, 1.01)]:
    s = [x for x in q if lo <= x["r"] < hi]
    if s: print(f"  r[{lo},{hi}) links {len(s)} g8-hot jaccard {np.mean([x['jac'] for x in s]):.2f}")
T = defaultdict(list)
for k in keys:
    for i in range(len(F[k]["P"])): T[find((k, i))].append((k, i))
nv = np.array([len(t) for t in T.values()])
print("tracks", len(T), "modules", nv.sum(), "views/track dist", Counter(np.minimum(nv, 6)).most_common())
mt = [t for t in T.values() if len(t) >= 2]
fr = np.array([np.mean([F[k]["hot"][i] for k, i in t]) for t in mt]); nh = np.array([sum(F[k]["hot"][i] for k, i in t) for t in mt])
print("multi-view tracks", len(mt), "with any g8 hot", int((nh > 0).sum()), "hot-fraction in those: pct", np.percentile(fr[nh > 0], [10, 25, 50, 75, 90]).round(2) if (nh > 0).any() else None)
print("g8 hot modules in multi-view tracks", int(nh.sum()), "of", sum(sum(F[k]["hot"]) for k in keys))
print("in tracks where all views hot", int(nh[fr == 1].sum()), "| where <50% hot", int(nh[(fr < .5) & (nh > 0)].sum()), "| missing views (non-hot views in tracks >=50% hot)", int(sum(len(t) - n for t, n, f in zip(mt, nh, fr) if f >= .5 and f < 1)))
json.dump(dict(links=q, tracks=[[list(x) for x in t] for t in T.values()]), open(S / f"tetrack_{part}.json", "w"))
