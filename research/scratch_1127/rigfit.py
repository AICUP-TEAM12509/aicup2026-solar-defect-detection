"""Fit the EO->IR affine for colour frames by aligning EO module centroids (a15) to IR module centroids, jointly over
frames (RIG with linear part scaled by fx, fy and shifted by dx, dy). Sanity: grey frames should give ~(1, 1, 0, 0)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp49_crack_views import RIG
from scipy.spatial import cKDTree
S = Path(__file__).parent
cols = set(json.loads((S / "col/cols.json").read_text()))
a15 = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json").read_text(encoding="utf-8"))
R = np.array(RIG)
def cents(v): return np.array([np.asarray(o["points"], float).mean(0) for o in v])
def prep(keys):
    maps, E, F = [], [], []
    for f, k in enumerate(keys):
        ic = cents(a15[k]); pitch = np.median(cKDTree(ic).query(ic, 2)[0][:, 1])
        m = np.ones((512, 640), np.uint8); 
        for x, y in np.round(ic).astype(int):
            if 0 <= x < 640 and 0 <= y < 512: m[y, x] = 0
        d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        maps.append(np.exp(-(d / (.2 * pitch)) ** 2).astype(np.float32))
        ec = cents(a15[k.replace("/IR/", "/EO/")]); E.append(ec); F.append(np.full(len(ec), f))
    return np.stack(maps), np.concatenate(E), np.concatenate(F)
def search(keys, fxs, fys, dxs, dys):
    M, E, F = prep(keys); n = len(keys); out = []
    for fx in fxs:
        for fy in fys:
            L = R[:, :2] * [[fx], [fy]]; base = E @ L.T + R[:, 2]
            for dx in dxs:
                for dy in dys:
                    m = np.round(base + [dx, dy]).astype(int)
                    ok = (m[:, 0] >= 0) & (m[:, 0] < 640) & (m[:, 1] >= 0) & (m[:, 1] < 512)
                    v = np.zeros(len(m)); v[ok] = M[F[ok], m[ok, 1], m[ok, 0]]
                    cnt = np.bincount(F[ok], minlength=n); s = np.bincount(F[ok], weights=v[ok], minlength=n)
                    good = cnt >= 5
                    out.append((float((s[good] / cnt[good]).mean()) if good.any() else 0, fx, fy, dx, dy))
    out.sort(reverse=True); return out
def fit(keys, tag):
    c = search(keys, np.arange(.7, 1.31, .04), np.arange(.7, 1.31, .04), range(-160, 161, 8), range(-160, 161, 8))
    print(tag, "coarse", [tuple(round(float(x), 3) for x in b) for b in c[:3]], flush=True)
    _, fx, fy, dx, dy = c[0]
    f = search(keys, np.arange(fx - .04, fx + .041, .01), np.arange(fy - .04, fy + .041, .01), range(dx - 8, dx + 9, 2), range(dy - 8, dy + 9, 2))
    print(tag, "fine", [tuple(round(float(x), 3) for x in b) for b in f[:3]], flush=True)
    return f[0]
g = fit(sorted(k for k in a15 if "/IR/" in k and k not in cols)[::8], "grey")
c = fit(sorted(k for k in a15 if k in cols)[::2], "colour")
c2 = fit(sorted(k for k in a15 if k in cols)[1::2], "colour-other-half")
json.dump(dict(grey=g, colour=c, colour2=c2), open(S / "rigfit.json", "w"))
