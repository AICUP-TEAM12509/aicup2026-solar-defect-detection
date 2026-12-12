"""Test colour modules: direction-paired drop (16 sectors) with the exact a2grad geometry -> a2pdrop.json"""
import json, sys
from pathlib import Path
import cv2, numpy as np
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "scripts"))
from wp37_warm_module import temperature_index
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
base = json.loads((R / "submissions/gsw.json").read_text(encoding="utf-8"))
keys = sorted(json.load(open("palz.json", encoding="utf-8")))
out = []
for k in keys:
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    T = temperature_index(bgr, curve).astype(np.float32)
    fmax = float(np.percentile(T[T > 0], 99.9)); hotpix = T >= .98 * fmax
    for i, o in enumerate(base[k]):
        m = np.zeros(T.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(o["points"])).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool); h = m & hotpix
        if h.sum() == 0: continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(h.astype(np.uint8), 8)
        j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); core = lab == j
        ys, xs = np.nonzero(core); cy, cx = ys.mean(), xs.mean(); r = int(max(10, 3 * np.sqrt(core.sum())))
        y0, y1, x0, x1 = max(0, int(cy) - r), min(T.shape[0], int(cy) + r + 1), max(0, int(cx) - r), min(T.shape[1], int(cx) + r + 1)
        cw = core[y0:y1, x0:x1]; mw = m[y0:y1, x0:x1]; Tw = T[y0:y1, x0:x1]; hw = hotpix[y0:y1, x0:x1]
        d = cv2.distanceTransform((~cw).astype(np.uint8), cv2.DIST_L2, 3)
        use = mw & ~hw & (Tw > 0) & (d <= r); r13, r610 = use & (d <= 3), use & (d >= 6) & (d <= 10)
        yy, xx = np.mgrid[y0:y1, x0:x1]; ang = np.floor((np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi) * 16).astype(int) % 16
        ds = [float(np.median(Tw[r13 & (ang == a)]) - np.median(Tw[r610 & (ang == a)])) for a in range(16)
              if (r13 & (ang == a)).sum() >= 2 and (r610 & (ang == a)).sum() >= 2]
        out.append(dict(k=k, i=i, pdrop=float(np.median(ds)) if ds else None, ppos=float(np.mean(np.array(ds) > 0)) if ds else None, nsec=len(ds)))
json.dump(out, open("a2pdrop.json", "w")); print("mods", len(out), "with pdrop", sum(o["pdrop"] is not None for o in out))
