"""Per colour module: largest connected blob of near-saturated temperature index (>=250), its size, position, shape."""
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
    T = temperature_index(cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR), curve)
    for i, o in enumerate(gq[k]):
        m = np.zeros(T.shape, np.uint8); cv2.fillPoly(m, [np.round(np.asarray(o["points"])).astype(np.int32)], 1)
        ys, xs = np.nonzero(m); n = len(xs)
        r = dict(k=k, i=i, n=n)
        if n < 50: rows.append(r); continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        a = np.deg2rad(ang); u = np.array([np.cos(a), np.sin(a)]); v = np.array([-np.sin(a), np.cos(a)])
        if w < h: u, v, w, h = v, u, h, w
        hotm = ((T >= 250) & m.astype(bool)).astype(np.uint8)
        r["f250"] = float(hotm.sum() / n); r["med"] = float(np.median(T[m.astype(bool)]))
        nc, lab, st, cen = cv2.connectedComponentsWithStats(hotm, connectivity=8)
        if nc > 1:
            j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); ar = int(st[j, cv2.CC_STAT_AREA])
            by, bx = np.nonzero(lab == j)
            du = np.abs((bx - cx) * u[0] + (by - cy) * u[1]) / (w / 2); dv = np.abs((bx - cx) * v[0] + (by - cy) * v[1]) / (h / 2)
            r.update(barea=ar, bfrac=ar / n, bdu=float(np.mean(du)), bdv=float(np.mean(dv)), bdvmax=float(dv.max()), ncomp=nc - 1,
                     bext_long=float((du.max() - du.min())), bext_short=float(dv.max() - dv.min()))
        rows.append(r)
json.dump(rows, open("cres.json", "w")); print("done", len(rows))
