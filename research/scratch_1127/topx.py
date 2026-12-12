"""Per colour module: pixels at the top of the per-frame palette scale (temperature index), inside the module polygon."""
import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "scripts"))
from wp37_warm_module import temperature_index
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
base = json.loads((R / "submissions/g8p.json").read_text(encoding="utf-8"))
rows = []
for k in sorted(json.load(open("palz.json", encoding="utf-8"))):
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    T = temperature_index(bgr, curve).astype(np.float32)
    fmax = float(np.percentile(T[T > 0], 99.9)) if (T > 0).any() else 255.
    for i, o in enumerate(base[k]):
        m = np.zeros(T.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(o["points"])).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
        v = T[m] if m.any() else np.zeros(1)
        rows.append(dict(k=k, i=i, mx=float(v.max()), n250=int((v >= 250).sum()), n240=int((v >= 240).sum()), rel=float(v.max() / max(fmax, 1)), area=int(m.sum())))
json.dump(rows, open("topx.json", "w")); print("rows", len(rows))
