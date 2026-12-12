"""Neighbour regularity: |log area ratio| and short-side ratio between each module and its nearest same-size neighbour,
for GT vs our predictions.  If GT is as irregular as the error, annotation noise is the floor."""
import json, sys
from pathlib import Path
import numpy as np, shapely, shapely.wkb
from scipy.spatial import cKDTree
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src"))
from aicup_solar.official_data import polygon
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
def nb(polys):
    if len(polys) < 2: return []
    c = np.array([[p.centroid.x, p.centroid.y] for p in polys]); a = np.array([p.area for p in polys])
    t = cKDTree(c); dd, ii = t.query(c, 2)
    out = []
    for j in range(len(polys)):
        k = ii[j, 1]
        if dd[j, 1] < 2.5 * np.sqrt(a[j]): out.append((abs(np.log(a[j] / a[k])), np.sqrt(a[j])))
    return out
res = {m: {"gt": [], "pr": []} for m in ("EO", "IR")}
for s in d:
    m = s["metadata"]["modality"]
    gt = [polygon(sh["points"]) for sh in json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"] if sh["label"] == "solar_panel"]
    pr = [shapely.wkb.loads(bytes.fromhex(o["wkb"])) for o in s["instances"] if o["label"] == "solar_panel"]
    res[m]["gt"] += nb([g for g in gt if g.area > 0]); res[m]["pr"] += nb([p for p in pr if p.area > 0])
for m in res:
    for src in ("gt", "pr"):
        x = np.array(res[m][src]); v, L = x[:, 0], x[:, 1]
        sm = L < 25
        print(f"{m} {src}: n {len(v)} | |log area ratio| to nearest neighbour pct [50,75,90] {np.percentile(v, [50, 75, 90]).round(4)} | small(<25px sqrt-area) median {np.median(v[sm]) if sm.any() else float('nan'):.4f}")
