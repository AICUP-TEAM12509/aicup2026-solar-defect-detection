"""OOF: for IR GT hotspots, the best-overlapping predicted module polygon (any label) -> IoU, coverage, area ratio,
vs the same for IR GT panels.  Tells whether hotspot GT outlines differ from panel outlines (size / inset)."""
import json, sys, collections
from pathlib import Path
import numpy as np, shapely, shapely.wkb
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src"))
from aicup_solar.official_data import polygon
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
acc = collections.defaultdict(list)
for s in d:
    if s["metadata"]["modality"] != "IR": continue
    grp = Path(s["metadata"]["label_path"]).parts
    sh = json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"]
    pr = [shapely.wkb.loads(bytes.fromhex(o["wkb"])) for o in s["instances"] if o["label"] in ("solar_panel", "hotspot")]
    if not pr: continue
    P = np.array(pr, dtype=object)
    for o in sh:
        g = polygon(o["points"]); inter = shapely.area(shapely.intersection(g, P)); j = int(np.argmax(inter))
        if inter[j] <= 0: continue
        u = g.area + pr[j].area - inter[j]; iou = inter[j] / u
        acc[o["label"]].append((iou, inter[j] / g.area, pr[j].area / g.area, iou * inter[j] / g.area))
for k, v in acc.items():
    v = np.array(v); m = v[:, 0] >= .5
    print(k, "n", len(v), "IoU>=.5 frac %.3f" % m.mean(), "| among matched: IoU %.3f cov %.3f predArea/gtArea %.3f recallval %.3f" % tuple(np.median(v[m], 0)),
          "mean recallval %.3f" % v[m, 3].mean())
