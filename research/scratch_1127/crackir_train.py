"""Train calibration: P(EO crack | IR blob z of RIG-mapped IR module) on the grey training frames (GT polygons)."""
import json, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts"); sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
from wp49_crack_views import RIG, module_at, TRAIN
import aicup_solar.ir_blob as B
S = Path(__file__).parent; A = np.array(RIG)
rows = []
for n, f in enumerate(sorted((TRAIN / "train/IR/label").glob("*.json"))):
    ef = TRAIN / "train/EO/label" / f.name
    if not ef.exists(): continue
    ir = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    eo = [s for s in json.loads(ef.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    ip = [Polygon(s["points"]).buffer(0) for s in ir]; ep = [Polygon(s["points"]).buffer(0) for s in eo]
    rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(str(TRAIN / "train/IR/image" / (f.stem + ".jpg")), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    z = B.module_scores(rgb, ip)["z"]
    for i, pp in enumerate(ep):
        c = np.asarray(pp.centroid.coords[0]); q = A @ [c[0], c[1], 1]
        j = module_at(ip, q) if (0 <= q[0] < 640 and 0 <= q[1] < 512) else None
        if j is None: continue
        rows.append(dict(k=f.stem, crack=eo[i]["label"] == "crack", z=float(z[j]), irhot=ir[j]["label"] == "hotspot"))
    if n % 200 == 0: print(n, flush=True)
json.dump(rows, open(S / "crackir_train.json", "w"))
z = np.array([r["z"] for r in rows]); c = np.array([r["crack"] for r in rows]); h = np.array([r["irhot"] for r in rows])
print("mapped EO modules", len(rows), "cracks", int(c.sum()), "prevalence", round(c.mean(), 4))
print("P(z>=4|crack)", round(float((z[c] >= 4).mean()), 3), "P(z>=4|non-crack)", round(float((z[~c] >= 4).mean()), 4))
for lo, hi in [(-99, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 12), (12, 999)]:
    s = (z >= lo) & (z < hi)
    print(f"z [{lo},{hi}) n={int(s.sum()):6d} P(crack)={c[s].mean() if s.any() else 0:.3f} P(IR hot)={h[s].mean() if s.any() else 0:.3f}")
print("frames with any crack", len({r['k'] for r in rows if r['crack']}))
