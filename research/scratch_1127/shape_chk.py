"""Training label geometry by class: shape_type, point count, axis-alignment; aggregates only."""
import json, collections
from pathlib import Path
import numpy as np
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
st = collections.Counter(); npts = collections.Counter(); ax = collections.defaultdict(list); fill = collections.defaultdict(list)
import cv2
for s in d:
    mod = s["metadata"]["modality"]
    for sh in json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"]:
        L = sh["label"]; st[(mod, L, sh.get("shape_type"))] += 1; p = np.array(sh["points"], np.float32); npts[(mod, L, len(p))] += 1
        if len(p) >= 3:
            a = cv2.contourArea(p); x0, y0 = p.min(0); x1, y1 = p.max(0); fill[(mod, L)].append(a / max((x1 - x0) * (y1 - y0), 1e-6))
for k, v in sorted(st.items()): print("shape_type", k, v)
for k, v in sorted(npts.items()): print("npts", k, v)
for k, v in sorted(fill.items()): v = np.array(v); print("area/bbox", k, "n", len(v), "median %.3f  p10 %.3f  frac>.98 %.3f" % (np.median(v), np.percentile(v, 10), (v > .98).mean()))
