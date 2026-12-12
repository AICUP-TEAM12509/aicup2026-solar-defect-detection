"""GPT A2: around the saturated (frame-top) core, do the UNSATURATED pixels look like a local source (plane + decaying bump
from the core) or a smooth background (plane only)?  dBIC per colour module passing the 98% rule -> a2grad.json"""
import json, sys
from pathlib import Path
import cv2, numpy as np
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "scripts"))
from wp37_warm_module import temperature_index
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
base = json.loads((R / "submissions/gsw.json").read_text(encoding="utf-8"))
keys = sorted(json.load(open("palz.json", encoding="utf-8")))
SIG = [1., 2., 3., 5., 8.]
out = []
for k in keys:
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    T = temperature_index(bgr, curve).astype(np.float32)
    fmax = float(np.percentile(T[T > 0], 99.9)); hotpix = T >= .98 * fmax
    for i, o in enumerate(base[k]):
        m = np.zeros(T.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(o["points"])).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
        h = m & hotpix
        if h.sum() == 0: continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(h.astype(np.uint8), 8)
        j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); core = lab == j
        ys, xs = np.nonzero(core); cy, cx = ys.mean(), xs.mean()
        r = int(max(10, 3 * np.sqrt(core.sum())))
        y0, y1, x0, x1 = max(0, int(cy) - r), min(T.shape[0], int(cy) + r + 1), max(0, int(cx) - r), min(T.shape[1], int(cx) + r + 1)
        cw = core[y0:y1, x0:x1]; mw = m[y0:y1, x0:x1]; Tw = T[y0:y1, x0:x1]; hw = hotpix[y0:y1, x0:x1]
        d = cv2.distanceTransform((~cw).astype(np.uint8), cv2.DIST_L2, 3)
        use = mw & ~hw & (Tw > 0) & (d <= r)
        nu = int(use.sum())
        if nu < 12: out.append(dict(k=k, i=i, n=nu, dbic=None)); continue
        yy, xx = np.nonzero(use); t = Tw[use].astype(np.float64); dd = d[use].astype(np.float64)
        A0 = np.c_[np.ones(nu), (xx - cx) / r, (yy - cy) / r]
        c0, *_ = np.linalg.lstsq(A0, t, rcond=None); rss0 = float(((A0 @ c0 - t) ** 2).sum())
        best = (rss0, 0., 0.)
        for s in SIG:
            A1 = np.c_[A0, np.exp(-dd ** 2 / (2 * s * s))]
            c1, *_ = np.linalg.lstsq(A1, t, rcond=None); rss = float(((A1 @ c1 - t) ** 2).sum())
            if rss < best[0] and c1[3] > 0: best = (rss, s, float(c1[3]))
        dbic = nu * np.log(max(rss0, 1e-6) / max(best[0], 1e-6)) - 2 * np.log(nu)
        # also: how fast the unsaturated field falls off right next to the core (1-3 px ring vs 6-10 px ring)
        r13 = Tw[use & (d <= 3)]; r610 = Tw[use & (d >= 6) & (d <= 10)]
        drop = float(np.median(r13) - np.median(r610)) if len(r13) and len(r610) else None
        out.append(dict(k=k, i=i, n=nu, dbic=float(dbic), sig=best[1], amp=best[2], drop=drop, core=int(core.sum())))
json.dump(out, open("a2grad.json", "w")); print("mods", len(out), "with fit", sum(o["dbic"] is not None for o in out))
