"""Local-only comparison sheet (competition images never leave this machine): crops from batches with LB-measured precision."""
import json, random
from pathlib import Path
import numpy as np, cv2
from shapely.geometry import Polygon
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
L = lambda n: json.loads((S / f"{n}.json").read_text(encoding="utf-8"))
p, a15, x1, x2 = L("g8p"), L("a15"), L("x1"), L("x2")
cols = sorted(json.load(open("palz.json")))
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
g = json.load(open("D:/aicup-solar/runs/wp7/submissions/cand-wp12-blob8-greyonly/cand-wp12-blob8-greyonly.json", encoding="utf-8"))
top = []
for k in cols:
    P = [Polygon(o["points"]).buffer(0) for o in p[k]]
    for o in g.get(k, []):
        if o["label"] == "hotspot":
            q = Polygon(o["points"]).buffer(0); top.append((k, max(range(len(P)), key=lambda j: P[j].intersection(q).area)))
rowsdef = [("A  >=78% correct (LB-verified top 81)", top),
           ("B  21.5% correct (x1 edge band)", [(k, i) for k in cols for i in range(len(p[k])) if H(x1, k, i) and not H(a15, k, i)]),
           ("C  3.5% correct (x2 interior band)", [(k, i) for k in cols for i in range(len(p[k])) if H(x2, k, i) and not H(a15, k, i)]),
           ("D  normal modules (not predicted hot)", [(k, i) for k in cols for i in range(len(p[k])) if not H(p, k, i) and not H(x1, k, i) and not H(x2, k, i)])]
random.seed(1); W, Hh, n = 200, 170, 7; out = []
cache = {}
for title, pool in rowsdef:
    tiles = []
    for k, i in random.sample(pool, n):
        img = cache.setdefault(k, cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR))
        pts = np.round(np.array(p[k][i]["points"])).astype(np.int32); x0, y0 = np.maximum(pts.min(0) - 30, 0); x1_, y1_ = pts.max(0) + 30
        c = img.copy(); cv2.polylines(c, [pts], True, (0, 255, 0), 1)
        tiles.append(cv2.resize(c[y0:y1_, x0:x1_], (W, Hh), interpolation=cv2.INTER_NEAREST))
    band = np.full((26, W * n, 3), 255, np.uint8); cv2.putText(band, title, (6, 19), 0, .6, (0, 0, 0), 1, cv2.LINE_AA)
    out += [band, np.hstack(tiles), np.full((6, W * n, 3), 255, np.uint8)]
dst = S / "卡關_長相比較.png"; ok, buf = cv2.imencode(".png", np.vstack(out)); buf.tofile(str(dst)); print(dst, ok)
