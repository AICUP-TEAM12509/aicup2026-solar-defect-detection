"""Substring (bypass diode) pattern on colour test modules: canonical 48x32 raster of the palette temperature index,
three strips across the short side (rows 0-10, 11-21, 22-31 without the 2-cell border); per strip mean and p90."""
import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from wp37_warm_module import temperature_index
from aicup_solar.ir_blob import _canonical, GRID, BORDER
from aicup_solar.module_cls import module_quad
from shapely.geometry import Polygon
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
base = json.loads((R / "submissions/g8pw.json").read_text(encoding="utf-8"))
w, h = GRID; b = BORDER
cuts = np.linspace(b, h - b, 4).round().astype(int)
rows = []
for k in sorted(json.load(open("palz.json", encoding="utf-8"))):
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    T = temperature_index(bgr, curve).astype(np.float32)
    for i, o in enumerate(base[k]):
        p = Polygon(o["points"]).buffer(0)
        if p.geom_type == "MultiPolygon": p = max(p.geoms, key=lambda q: q.area)
        crop = _canonical(T, module_quad(p))[0][b:h - b, b:w - b]
        st = [crop[cuts[j] - b:cuts[j + 1] - b] for j in range(3)]
        # also thirds along the long side (some modules / layouts run substrings the other way)
        lc = np.linspace(0, crop.shape[1], 4).round().astype(int)
        sl = [crop[:, lc[j]:lc[j + 1]] for j in range(3)]
        rows.append(dict(k=k, i=i, sm=[float(s.mean()) for s in st], s90=[float(np.percentile(s, 90)) for s in st],
                         lm=[float(s.mean()) for s in sl], mean=float(crop.mean()), mx=float(crop.max()), md=float(np.median(crop))))
json.dump(rows, open("stripf.json", "w")); print("rows", len(rows))
