import json, sys, cv2, numpy as np
from pathlib import Path
from collections import Counter
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
sub = json.load(open("submissions/a15.json", encoding="utf-8"))
cols = json.load(open(sys.argv[1] + "/col/cols.json"))
rec = []
for k in cols:
    v = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    g = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY).astype(np.float32)
    for j, o in enumerate(sub[k]):
        P = np.asarray(o["points"], np.float32)
        x0, y0 = np.floor(P.min(0)).astype(int); x1, y1 = np.ceil(P.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(m, [np.round(P - [x0, y0]).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        patch = g[y0:y1 + 1, x0:x1 + 1][:m.shape[0], :m.shape[1]]
        m = m[:patch.shape[0], :patch.shape[1]]
        if m.sum() < 50: continue
        vals = np.where(m > 0, patch, -1)
        iy, ix = np.unravel_index(np.argmax(vals), vals.shape)
        ys, xs = np.nonzero(m)
        fy = (iy - ys.min()) / max(ys.max() - ys.min(), 1); fx = (ix - xs.min()) / max(xs.max() - xs.min(), 1)
        med = float(np.median(patch[m > 0]))
        rec.append((k, j, bool(o["label"] == "hotspot"), round(float(fx), 3), round(float(fy), 3), float(vals.max() - med), int(xs.max() - xs.min()), int(ys.max() - ys.min())))
json.dump(rec, open(sys.argv[1] + "/col/peaks.json", "w"))
a = np.array([(r[2], r[3], r[4], r[5]) for r in rec], float)
H = a[:, 0] > 0
print("portrait frac", np.mean([r[7] > r[6] for r in rec]))
for name, sel in [("hot", H), ("panel", ~H)]:
    h, _, _ = np.histogram2d(a[sel, 2], a[sel, 1], bins=[10, 5], range=[[0, 1], [0, 1]])
    print(name, sel.sum()); print((h / h.sum() * 100).round(1))
