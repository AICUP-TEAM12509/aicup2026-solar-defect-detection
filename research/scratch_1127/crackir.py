"""Label-free consistency: does IR thermal evidence (grey-frame blob z of the RIG-mapped IR module) corroborate EO crack
candidates in test? For each test EO module of a grey-paired frame: official multi-scale ensemble score (WP50 runs, mean),
t2 label, and IR blob z / a15 IR label of the IR module that contains the RIG-mapped centroid."""
import json, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon, box
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts"); sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
from wp49_crack_views import RIG, module_at, TEST
import aicup_solar.ir_blob as B
S = Path(__file__).parent
SUB = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
cols = set(json.loads((S / "col/cols.json").read_text()))
a15 = json.loads((SUB / "a15.json").read_text(encoding="utf-8")); t2 = json.loads((SUB / "t2.json").read_text(encoding="utf-8"))
RUNS = ["eo_1280_plain", "eo_1280_aug", "eo_1600_plain", "eo_960_plain"]; RD = Path("D:/aicup-solar/runs/wp50")
A = np.array(RIG)
rows = []
for n, ki in enumerate(sorted(k for k in a15 if "/IR/" in k)):
    ke = ki.replace("/IR/", "/EO/")
    ip = [Polygon(o["points"]).buffer(0) for o in a15[ki]]; ep = [Polygon(o["points"]).buffer(0) for o in a15[ke]]
    rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(str(TEST / ki), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    z = B.module_scores(rgb, ip)["z"]
    sc = np.zeros((len(RUNS), len(ep)))
    for r, run in enumerate(RUNS):
        f = RD / run / "labels" / (Path(ke).stem + ".txt")
        if not f.exists(): continue
        for line in f.read_text().split("\n"):
            if not line.strip(): continue
            c, x, y, w, h, conf = map(float, line.split())
            b = box((x - w / 2) * 1920, (y - h / 2) * 1080, (x + w / 2) * 1920, (y + h / 2) * 1080)
            for i, pp in enumerate(ep):
                if pp.intersects(b):
                    iou = pp.intersection(b).area / (pp.union(b).area + 1e-9)
                    if iou >= .3: sc[r, i] = max(sc[r, i], conf)
    ens = sc.mean(0)
    for i, pp in enumerate(ep):
        c = np.asarray(pp.centroid.coords[0]); q = A @ [c[0], c[1], 1]
        j = module_at(ip, q) if (0 <= q[0] < 640 and 0 <= q[1] < 512) else None
        rows.append(dict(ke=ke, i=i, ens=float(ens[i]), t2=t2[ke][i]["label"], a15=a15[ke][i]["label"], colour=ki in cols,
                         j=j, z=float(z[j]) if j is not None else None, irlab=a15[ki][j]["label"] if j is not None else None))
    if n % 100 == 0: print(n, flush=True)
json.dump(rows, open(S / "crackir.json", "w"))
for col in [False, True]:
    R = [r for r in rows if r["colour"] == col and r["z"] is not None]
    print("colour" if col else "grey", "mapped EO modules", len(R), "of", sum(r["colour"] == col for r in rows))
    for name, sel in [("t2 crack", lambda r: r["t2"] == "crack"), ("ens>=.3 panel", lambda r: r["t2"] != "crack" and r["ens"] >= .3),
                      ("ens .1-.3 panel", lambda r: r["t2"] != "crack" and .1 <= r["ens"] < .3), ("ens .03-.1 panel", lambda r: r["t2"] != "crack" and .03 <= r["ens"] < .1),
                      ("ens .01-.03", lambda r: r["t2"] != "crack" and .01 <= r["ens"] < .03), ("ens<.01 panel", lambda r: r["t2"] != "crack" and r["ens"] < .01)]:
        s = [r for r in R if sel(r)]
        if not s: continue
        zz = np.array([r["z"] for r in s])
        print(f"  {name:18s} n={len(s):6d}  z>=4 {np.mean(zz >= 4):.3f}  z>=6 {np.mean(zz >= 6):.3f}  z>=8 {np.mean(zz >= 8):.3f}  median z {np.median(zz):.2f}")
