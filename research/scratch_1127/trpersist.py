"""Train IR with fixed links: for every module with blob z>=thr in a view, its z in linked views of the same physical
module (tracks from trtrack logic re-run) -> P(labelled hotspot | persistent) vs P(labelled | transient)."""
import json, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon, Point
from scipy.spatial import cKDTree
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src"); sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp49_crack_views import link, project, read_grey, TRAIN
from aicup_solar.ir_blob import module_scores
fr = json.load(open("D:/aicup-solar/runs/wp35/comp/frames.json", encoding="utf-8")); grp = {Path(f["image"]).stem: f["group"] for f in fr}
F = {}
for f in sorted((TRAIN / "train/IR/label").glob("*.json")):
    sh = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    P = [Polygon(s["points"]).buffer(0) for s in sh]; P = [max(p.geoms, key=lambda q: q.area) if p.geom_type == "MultiPolygon" else p for p in P]
    if len(P) < 2: continue
    img = read_grey(TRAIN / "train/IR/image" / (f.stem + ".jpg"))
    F[f.stem] = dict(g=grp[f.stem], P=P, C=np.array([p.centroid.coords[0] for p in P]), lab=np.array([s["label"] == "hotspot" for s in sh]), img=img,
                     z=np.asarray(module_scores(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), P)["z"], float))
other = defaultdict(list)
for g in sorted({d["g"] for d in F.values()}):
    keys = [k for k in F if F[k]["g"] == g]
    for ka, kb, H in link({k: F[k]["img"] for k in keys}, topk=6, min_inliers=40):
        A, B = F[ka], F[kb]; Q = np.array([project(H, c) for c in A["C"]]); d, j = cKDTree(B["C"]).query(Q)
        pitch = np.median(cKDTree(B["C"]).query(B["C"], 2)[0][:, 1])
        for i, (q, jj, dd) in enumerate(zip(Q, j, d)):
            if dd < .35 * pitch and B["P"][jj].contains(Point(q)): other[(ka, i)].append(float(B["z"][jj]))
rows = [dict(k=k, i=i, g=d["g"], z=float(d["z"][i]), lab=bool(d["lab"][i]), oth=other.get((k, i), [])) for k, d in F.items() for i in range(len(d["P"]))]
json.dump(rows, open("trpersist.json", "w"))
for zlo, zhi in [(3, 5), (5, 8), (8, 999)]:
    s = [r for r in rows if zlo <= r["z"] < zhi and r["oth"]]
    per = [r for r in s if np.median(r["oth"]) >= 2]; tra = [r for r in s if np.median(r["oth"]) < 1]
    print(f"z[{zlo},{zhi}) linked {len(s)} | persistent(median other z>=2) n {len(per)} P(hot) {np.mean([r['lab'] for r in per]) if per else 0:.2f} groups {sorted({r['g'] for r in per})} | transient(<1) n {len(tra)} P(hot) {np.mean([r['lab'] for r in tra]) if tra else 0:.2f} groups {sorted({r['g'] for r in tra})}")
