"""Test IR: grey vs colour frames (channel spread), module counts per frame, our gcb hotspot counts, by module-count bin
(bins chosen to mirror training groups: <=12 like G01/G04/G07/G10, 13-40 like G03/G11/G05, >40 like G02/G09/G12)."""
import json
from pathlib import Path
import numpy as np, cv2
from collections import Counter
IMG = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
d = json.load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gcb.json", encoding="utf-8"))
rows = []
for k, v in d.items():
    if "/IR/" not in k: continue
    b = cv2.imdecode(np.fromfile(str(IMG / k), np.uint8), cv2.IMREAD_COLOR).astype(np.int16)
    fg = b.max(2) > 10; col = np.abs(b[..., 0] - b[..., 2])[fg].mean() > 8
    rows.append((col, len(v), sum(o["label"] == "hotspot" for o in v)))
R = np.array(rows)
for c in (0, 1):
    s = R[R[:, 0] == c]; print("colour" if c else "grey", "frames", len(s), "modules median", np.median(s[:, 1]), "hot", s[:, 2].sum(), "frames with hot", (s[:, 2] > 0).sum())
    for lo, hi in ((0, 12), (13, 40), (41, 999)):
        t = s[(s[:, 1] >= lo) & (s[:, 1] <= hi)]; print(f"   mods {lo}-{hi}: frames {len(t)} hot {t[:, 2].sum()} frames_with_hot {(t[:, 2] > 0).sum()}")
