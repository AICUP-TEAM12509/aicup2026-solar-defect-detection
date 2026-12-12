"""Per colour module: absolute peak temperature index, median, edge-band (long-side) max, short-side-end max,
and per-frame robust z of each. Then compare LB-measured pools."""
import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "scripts"))
from wp37_warm_module import temperature_index
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
gq = json.loads((R / "submissions/gq.json").read_text(encoding="utf-8"))
keys = sorted(json.load(open("palz.json", encoding="utf-8")))
rows = []
for k in keys:
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    T = temperature_index(bgr, curve).astype(np.float32)
    fr = []
    for i, o in enumerate(gq[k]):
        pts = np.asarray(o["points"], np.float32); m = np.zeros(T.shape, np.uint8); cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        ys, xs = np.nonzero(m)
        if len(xs) < 50: fr.append(None); continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        a = np.deg2rad(ang); u = np.array([np.cos(a), np.sin(a)]); v = np.array([-np.sin(a), np.cos(a)])
        if w < h: u, v, w, h = v, u, h, w
        du = np.abs((xs - cx) * u[0] + (ys - cy) * u[1]) / (w / 2); dv = np.abs((xs - cx) * v[0] + (ys - cy) * v[1]) / (h / 2)
        val = T[ys, xs]
        inner = (du < .8) & (dv < .7)
        lng = (dv >= .7) & (du < .9); sht = (du >= .8)
        f = dict(pk=float(val.max()), med=float(np.median(val)), p90=float(np.percentile(val, 90)),
                 lmax=float(val[lng].max()) if lng.any() else np.nan, smax=float(val[sht].max()) if sht.any() else np.nan,
                 imax=float(val[inner].max()) if inner.any() else np.nan)
        f["ct"] = f["pk"] - f["med"]; f["lct"] = f["lmax"] - f["med"]; f["ict"] = f["imax"] - f["med"]
        fr.append(f)
    names = ["pk", "med", "p90", "lmax", "smax", "imax", "ct", "lct", "ict"]
    for n in names:
        v = np.array([f[n] if f else np.nan for f in fr]); md = np.nanmedian(v); mad = np.nanmedian(np.abs(v - md)) * 1.4826 + 1e-3
        for f, x in zip(fr, v):
            if f: f[n + "_z"] = float((x - md) / mad)
    for i, f in enumerate(fr):
        rows.append(dict(k=k, i=i, **(f or {})))
json.dump(rows, open("feat2.json", "w"))
print("done", len(rows))
