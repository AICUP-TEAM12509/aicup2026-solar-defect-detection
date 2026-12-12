import json, cv2, numpy as np
from pathlib import Path
from collections import Counter
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
sub = json.load(open("submissions/a15.json", encoding="utf-8"))
cols = json.load(open(r"%s/col/cols.json" % __import__('sys').argv[1]))
rows = []
from shapely.geometry import Polygon
for k in cols:
    ms = sub[k]
    areas = [Polygon(o["points"]).area for o in ms]
    nh = sum(o["label"] == "hotspot" for o in ms)
    rows.append((k.split("/")[-1][:-4], len(ms), int(np.median(areas)), nh))
rows.sort(key=lambda r: r[2])
import statistics
print("modules/frame median", statistics.median(r[1] for r in rows))
for q in [0, .25, .5, .75, 1]:
    r = rows[min(int(q * len(rows)), len(rows) - 1)]; print(q, r)
# hotspots per frame vs module size bins
bins = [(0, 800), (800, 2000), (2000, 5000), (5000, 1e9)]
for lo, hi in bins:
    sel = [r for r in rows if lo <= r[2] < hi]
    print((lo, hi), "frames", len(sel), "modules", sum(r[1] for r in sel), "hot", sum(r[3] for r in sel), "hot/frame", round(sum(r[3] for r in sel) / max(len(sel), 1), 2))
print([r for r in rows if r[2] < 800][:8])
