"""Grey IR frames: same 'module reaches the frame top' feature as topx.py, on grey intensity (g8pw polygons)."""
import json
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
base = json.loads((R / "submissions/g8pw.json").read_text(encoding="utf-8"))
pal = set(json.load(open("palz.json", encoding="utf-8")))
rows = []
for k in sorted(k for k in base if "/IR/" in k and k not in pal):
    T = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    fmax = float(np.percentile(T[T > 0], 99.9)) if (T > 0).any() else 255.
    U = np.zeros(T.shape, np.uint8)
    for o in base[k]: cv2.fillPoly(U, [np.round(np.array(o["points"])).astype(np.int32)], 1)
    umax = float(np.percentile(T[U.astype(bool)], 99.9)) if U.any() else fmax
    for i, o in enumerate(base[k]):
        m = np.zeros(T.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(o["points"])).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
        v = T[m] if m.any() else np.zeros(1)
        rows.append(dict(k=k, i=i, hot=o["label"] == "hotspot", mx=float(v.max()), rel=float(v.max() / max(fmax, 1)), relu=float(v.max() / max(umax, 1)),
                         n250=int((v >= 250).sum()), area=int(m.sum()), fmax=fmax))
json.dump(rows, open("greytop.json", "w")); print("rows", len(rows), "frames", len({r["k"] for r in rows}))
