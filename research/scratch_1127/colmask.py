import json, sys, cv2, numpy as np
from collections import Counter
from pathlib import Path
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
sub = json.load(open("submissions/a15.json", encoding="utf-8"))
out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
cols = []
for k in sorted(sub):
    if "/IR/" not in k: continue
    v = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    if float(np.abs(v.astype(np.int16) - v.mean(2, keepdims=True)).mean()) >= 3:
        cols.append(k)
print(len(cols))
# mask components vs predicted polygons: area of mask not covered by any predicted polygon, small isolated pieces
st = Counter(); rows = []
for k in cols:
    v = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    m = (v.max(2) > 8).astype(np.uint8)
    pm = np.zeros_like(m)
    for o in sub[k]:
        cv2.fillPoly(pm, [np.round(np.asarray(o["points"])).astype(np.int32)], 1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    areas = sorted(stats[1:, 4].tolist(), reverse=True)
    unc = int((m & (1 - pm)).sum()); ext = int((pm & (1 - m)).sum())
    rows.append((k, n - 1, areas[:3], areas[-3:], int(m.sum()), unc, ext, Counter(o["label"] for o in sub[k])["hotspot"], len(sub[k])))
rows.sort(key=lambda r: -r[5] / max(r[4], 1))
for r in rows[:15]: print(r)
print("median comps", np.median([r[1] for r in rows]), "median uncovered frac", np.median([r[5] / r[4] for r in rows]), "median extra frac", np.median([r[6] / r[4] for r in rows]))
json.dump(cols, open(out / "cols.json", "w"))
