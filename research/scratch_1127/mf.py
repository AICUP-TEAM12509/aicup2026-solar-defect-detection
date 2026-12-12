"""Cell-scale matched filter on test colour IR (GPT idea: partial/whole-cell heating, weak but spatially extended).
Same top-hat residual as ir_blob.module_scores (module background removed, repeated structure removed), but on the
palette temperature index, and scored by the max of box means at cell scale instead of the 3x3 peak. Per-frame robust z.
Writes mf.json rows (k, i, zpk, zc4, zc6, zc9, area)."""
import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from wp37_warm_module import temperature_index
from aicup_solar.ir_blob import _canonical, GRID, BORDER, REPEAT_QUANTILE, MIN_REPEAT_MODULES, BACKGROUND_KERNEL
from aicup_solar.module_cls import module_quad
from shapely.geometry import Polygon
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
base = json.loads((R / "submissions/g8p.json").read_text(encoding="utf-8"))
keys = sorted(json.load(open("palz.json", encoding="utf-8")))
w, h = GRID
inner = np.zeros((h, w), bool); inner[BORDER:h - BORDER, BORDER:w - BORDER] = True
rows = []
for k in keys:
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    T = temperature_index(bgr, curve).astype(np.float32)
    n = len(base[k]); hats = np.zeros((n, h, w), np.float32)
    for i, o in enumerate(base[k]):
        p = Polygon(o["points"]).buffer(0)
        if p.geom_type == "MultiPolygon": p = max(p.geoms, key=lambda q: q.area)
        crop, _, _ = _canonical(T, module_quad(p))
        bg = cv2.medianBlur(cv2.copyMakeBorder(np.clip(crop, 0, 255).astype(np.uint8), 8, 8, 8, 8, cv2.BORDER_REFLECT), BACKGROUND_KERNEL)[8:-8, 8:-8]
        hats[i] = crop - bg.astype(np.float32)
    if n >= MIN_REPEAT_MODULES:
        stack = np.concatenate([hats, hats[:, ::-1, ::-1]])
        hats = np.clip(hats - np.percentile(stack, REPEAT_QUANTILE, axis=0), 0, None)
    else:
        hats = np.clip(hats, 0, None)
    feats = {}
    for name, s in [("pk", 3), ("c4", 4), ("c6", 6), ("c9", 9)]:
        v = []
        for i in range(n):
            f = cv2.GaussianBlur(hats[i], (3, 3), 0) if name == "pk" else cv2.blur(hats[i], (s, s))
            v.append(float(np.where(inner, f, 0).max()))
        v = np.array(v); md = np.median(v); sc = max(1.4826 * np.median(np.abs(v - md)), 1e-3)
        feats[name] = (v - md) / sc
    for i in range(n):
        rows.append(dict(k=k, i=i, hot=base[k][i]["label"] == "hotspot", **{"z" + a: float(b[i]) for a, b in feats.items()}))
json.dump(rows, open("mf.json", "w"))
print("rows", len(rows), "frames", len(keys))
