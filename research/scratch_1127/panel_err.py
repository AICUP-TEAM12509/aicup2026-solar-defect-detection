"""Decompose matched panel IoU loss: position (centroid shift), size (area ratio), residual shape; per-frame coherence."""
import json, sys, collections
from pathlib import Path
import numpy as np, shapely, shapely.wkb
from shapely import affinity
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src"))
from aicup_solar.official_scoring import class_image
from aicup_solar.official_data import polygon
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
C = "solar_panel"; O = lambda p: type("O", (), {"polygon": p})()
rows = []
for s in d:
    mod = s["metadata"]["modality"]
    gt = [polygon(sh["points"]) for sh in json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"] if sh["label"] == C]
    pr = [shapely.wkb.loads(bytes.fromhex(o["wkb"])) for o in s["instances"] if o["label"] == C]
    r = class_image([O(p) for p in gt], [O(p) for p in pr])
    for i, j in r["matches"]:
        g, p = gt[i], pr[j]; gc, pc = g.centroid, p.centroid
        L = np.sqrt(g.area); dx, dy = pc.x - gc.x, pc.y - gc.y
        pt = affinity.translate(p, -dx, -dy)
        iou_t = g.intersection(pt).area / g.union(pt).area
        k = np.sqrt(g.area / p.area); ps = affinity.scale(pt, k, k, origin=(gc.x, gc.y))
        iou_s = g.intersection(ps).area / g.union(ps).area
        # local axis of the GT (min rotated rect) -> shift along short / long axis
        mr = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
        e1, e2 = mr[1] - mr[0], mr[2] - mr[1]
        a_long, a_short = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1)
        ul, us = a_long / np.linalg.norm(a_long), a_short / np.linalg.norm(a_short)
        short = min(np.linalg.norm(e1), np.linalg.norm(e2))
        rows.append(dict(mod=mod, k=s["sample_id"], iou=r["iou"][i, j], iou_t=iou_t, iou_s=iou_s, ar=p.area / g.area,
                         sl=float(np.dot([dx, dy], ul)), ss=float(np.dot([dx, dy], us)), short=short, L=L))
json.dump(rows, open("panel_err.json", "w"))
for mod in ("EO", "IR"):
    q = [x for x in rows if x["mod"] == mod]
    f = lambda key: np.array([x[key] for x in q])
    iou, it, is_, ar, ss, sl, sh = f("iou"), f("iou_t"), f("iou_s"), f("ar"), f("ss"), f("sl"), f("short")
    print(f"{mod} n={len(q)} | mean IoU raw {iou.mean():.4f} -> centroid-aligned {it.mean():.4f} -> +area-matched {is_.mean():.4f}")
    print(f"   area ratio pred/GT pct [10,25,50,75,90] {np.percentile(ar, [10, 25, 50, 75, 90]).round(3)} | mean {ar.mean():.3f}")
    print(f"   |shift| along short axis / short side pct {np.percentile(np.abs(ss) / sh, [50, 75, 90]).round(3)} | along long axis / short side {np.percentile(np.abs(sl) / sh, [50, 75, 90]).round(3)}")
    for lo, hi in [(0, 25), (25, 40), (40, 80), (80, 1e9)]:
        m = (sh >= lo) & (sh < hi)
        if m.sum(): print(f"   short side {lo}-{hi:.0f}px n={m.sum():5d} IoU {iou[m].mean():.4f} aligned {it[m].mean():.4f} +area {is_[m].mean():.4f} | area ratio med {np.median(ar[m]):.3f} | median |short shift| {np.median(np.abs(ss[m])):.2f}px")
    # frame coherence of the shift: share of shift variance explained by the frame mean
    fr = collections.defaultdict(list)
    for x in q: fr[x["k"]].append((x["ss"] / x["short"], x["sl"] / x["short"]))
    tot = np.var(np.array([v for vs in fr.values() for v in vs]), axis=0).sum()
    within = np.mean([np.var(np.array(vs), axis=0).sum() for vs in fr.values() for _ in vs])
    print(f"   shift variance explained by frame mean: {1 - within / tot:.2f}")
