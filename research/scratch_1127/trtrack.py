"""Train IR: group-wise view links (fixed wp49 link scaling) -> physical module tracks (union-find), then
how many independent hotspot modules the 444 labels come from and how consistently each is labelled across views."""
import json, sys
from collections import defaultdict, Counter
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon
from scipy.spatial import cKDTree
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp49_crack_views import link, project, read_grey, TRAIN
S = Path(__file__).parent
samp = {}
for s in json.load(open("D:/aicup-solar/runs/wp7/prepared/train.json", encoding="utf-8"))["samples"] if False else []:
    pass
# group id per frame from wp35 frames.json (sid -> group, image name)
fr = json.load(open("D:/aicup-solar/runs/wp35/comp/frames.json", encoding="utf-8"))
grp = {Path(f["image"]).stem: f["group"] for f in fr}
frames = {}
for f in sorted((TRAIN / "train/IR/label").glob("*.json")):
    sh = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    P = [Polygon(s["points"]).buffer(0) for s in sh]
    P = [max(p.geoms, key=lambda q: q.area) if p.geom_type == "MultiPolygon" else p for p in P]
    frames[f.stem] = dict(g=grp[f.stem], P=P, C=np.array([p.centroid.coords[0] for p in P]) if P else np.zeros((0, 2)),
                          lab=[s["label"] == "hotspot" for s in sh], img=read_grey(TRAIN / "train/IR/image" / (f.stem + ".jpg")))
for k, d in frames.items():
    im = d["img"]; d["med"] = []
    for p in d["P"]:
        m = np.zeros(im.shape, np.uint8); cv2.fillPoly(m, [np.int32(np.asarray(p.exterior.coords))], 1)
        d["med"].append(float(np.median(im[m > 0])) if m.any() else 0.)
def rc(a, b): return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
parent = {}
def find(x):
    while parent.setdefault(x, x) != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
stats = Counter(); linkq = []
for g in sorted({d["g"] for d in frames.values()}):
    keys = [k for k in frames if frames[k]["g"] == g and len(frames[k]["P"]) >= 2]
    L = link({k: frames[k]["img"] for k in keys}, topk=6, min_inliers=40)
    for ka, kb, H in L:
        if ka > kb: continue
        A, B = frames[ka], frames[kb]
        Q = np.array([project(H, c) for c in A["C"]]); tree = cKDTree(B["C"])
        d, j = tree.query(Q)
        pitch = np.median(cKDTree(B["C"]).query(B["C"], 2)[0][:, 1]) if len(B["C"]) > 1 else 50
        inside = np.array([B["P"][jj].contains(__import__("shapely").geometry.Point(q)) for q, jj in zip(Q, j)])
        ok = inside & (d < .35 * pitch)
        if ok.sum() < 3: stats["few"] += 1; continue
        i_ = np.nonzero(ok)[0]
        r = rc(np.array(A["med"])[i_], np.array(B["med"])[j[i_]]) if ok.sum() >= 5 else np.nan
        ha = np.array(A["lab"])[i_]; hb = np.array(B["lab"])[j[i_]]
        linkq.append(dict(g=g, a=ka, b=kb, n=int(ok.sum()), r=r, hot_a=int(ha.sum()), hot_b=int(hb.sum()), both=int((ha & hb).sum())))
        if not (r >= .5): stats["lowcorr"] += 1; continue
        stats["used"] += 1
        for i in i_: union((ka, int(i)), (kb, int(j[i])))
json.dump(linkq, open(S / "trtrack_links.json", "w"))
print("links", stats)
tracks = defaultdict(list)
for k, d in frames.items():
    for i in range(len(d["P"])): tracks[find((k, i))].append((k, i))
print("group | hot labels | hot tracks (>=1 hot view) | views/track pct | label consistency (hot views / track views) pct | tracks with 1 view")
out = {}
for g in sorted({d["g"] for d in frames.values()}):
    T = [t for t in tracks.values() if frames[t[0][0]]["g"] == g]
    H = [t for t in T if any(frames[k]["lab"][i] for k, i in t)]
    nh = sum(frames[k]["lab"][i] for t in T for k, i in t)
    if not nh: continue
    nv = np.array([len({k for k, _ in t}) for t in H]); cons = np.array([sum(frames[k]["lab"][i] for k, i in t) / len(t) for t in H])
    hv = np.array([sum(frames[k]["lab"][i] for k, i in t) for t in H])
    print(f"{g} | {nh} | {len(H)} | views p50 {np.median(nv):.0f} p90 {np.percentile(nv,90):.0f} max {nv.max()} | cons p25 {np.percentile(cons,25):.2f} p50 {np.median(cons):.2f} | single-view {int((nv==1).sum())} | top-5 hot-view counts {sorted(hv)[-5:]}")
    out[g] = [[(k, i, frames[k]["lab"][i]) for k, i in t] for t in H]
json.dump(out, open(S / "trtrack_hot.json", "w"))
