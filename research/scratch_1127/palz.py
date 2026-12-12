"""Palette-position blob z for the 200 pseudo-colour test IR frames.
One global ironbow curve (all colour frames: quantised colours -> MST longest path, oriented dark->bright),
every pixel projected onto the polyline (arc length -> 0..255). Then aicup_solar.ir_blob.module_scores is run with
luminance (as a15) and with the palette position, on the a15 module polygons. Saves per-module z for both."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial.distance import cdist
from shapely.geometry import Polygon

sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
import aicup_solar.ir_blob as B  # noqa: E402

S = Path(__file__).parent
SUB = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
a15 = json.loads((SUB / "a15.json").read_text(encoding="utf-8"))
cols = json.loads((S / "col/cols.json").read_text())
imgs = {k: cv2.cvtColor(cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for k in cols}

# ---- global curve
px = np.concatenate([im[im.max(2) > 10][::3] for im in imgs.values()])
q = (px // 6).astype(np.int32)
key = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
mean = np.stack([np.bincount(inv, weights=px[:, j].astype(float), minlength=len(u)) for j in range(3)], 1) / cnt[:, None]
keep = np.argsort(-cnt)[:2500]
colors, counts = mean[keep], cnt[keep]
E = cdist(colors, colors); E[E == 0] = 1e-9; np.fill_diagonal(E, 0)
T = minimum_spanning_tree(E); T = T + T.T
first = int(np.argmax(dijkstra(T, indices=0)))
dist, par = dijkstra(T, indices=first, return_predecessors=True)
last = int(np.argmax(dist))
path = [last]
while path[-1] != first:
    path.append(int(par[path[-1]]))
curve = colors[np.array(path[::-1])]
lum = curve @ np.array([.299, .587, .114])
if lum[-1] < lum[0]:
    curve = curve[::-1]
# smooth the path (MST zig-zags through JPEG noise)
k = 9
pad = np.pad(curve, ((k // 2, k // 2), (0, 0)), mode="edge")
curve = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(3)], 1)
delta = np.diff(curve, axis=0); seg = np.linalg.norm(delta, axis=1); arc = np.r_[0, np.cumsum(seg)]
print("curve points", len(curve), "coverage", round(float(counts[np.isin(np.arange(len(colors)), path)].sum() / counts.sum()), 3),
      "start", curve[0].round(), "end", curve[-1].round())
for f in [0, .2, .4, .6, .8, 1]:
    i = min(int(f * (len(curve) - 1)), len(curve) - 1); print(f"  {f:.1f} rgb", curve[i].round(), "lum", round(float(curve[i] @ [.299, .587, .114]), 1))
den = np.maximum(seg ** 2, 1e-12)


def palpos(rgb):
    m = rgb.max(2) > 10
    p = rgb[m].astype(np.int32)
    kk = p[:, 0] * 65536 + p[:, 1] * 256 + p[:, 2]
    uu, ii = np.unique(kk, return_inverse=True)
    val = np.stack([uu // 65536, (uu // 256) % 256, uu % 256], 1).astype(float)
    out = np.empty(len(uu)); err = np.empty(len(uu))
    for s in range(0, len(uu), 2048):
        v = val[s:s + 2048][:, None, :] - curve[None, :-1, :]
        t = np.clip((v * delta[None]).sum(2) / den, 0, 1)
        r = np.square(v - t[..., None] * delta[None]).sum(2); b = r.argmin(1); row = np.arange(len(v))
        out[s:s + len(v)] = arc[b] + t[row, b] * seg[b]; err[s:s + len(v)] = np.sqrt(r[row, b])
    g = np.zeros(rgb.shape[:2], np.float32)
    g[m] = (out[ii] / arc[-1] * 255).astype(np.float32)
    return g, float(np.median(err[ii]))


rows = {}
errs = []
for n, k in enumerate(cols):
    rgb = imgs[k]
    polys = [Polygon(o["points"]).buffer(0) for o in a15[k]]
    B.thermal_intensity = lambda x: cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY).astype(np.float32)
    sl = B.module_scores(rgb, polys)
    g, e = palpos(rgb); errs.append(e)
    B.thermal_intensity = lambda x, g=g: g
    sp = B.module_scores(rgb, polys)
    # module brightness (median palette position inside the module)
    med = []
    for o in a15[k]:
        mk = np.zeros(g.shape, np.uint8); cv2.fillPoly(mk, [np.round(np.asarray(o["points"])).astype(np.int32)], 1)
        med.append(float(np.median(g[mk > 0])) if mk.any() else 0.)
    rows[k] = dict(zl=sl["z"].tolist(), zp=sp["z"].tolist(), al=sl["area"].tolist(), ap=sp["area"].tolist(), med=med,
                   lab=[o["label"] for o in a15[k]])
    if n % 50 == 0:
        print(n, k, flush=True)
print("median projection error (RGB units)", round(float(np.median(errs)), 2), "p90", round(float(np.percentile(errs, 90)), 2))
json.dump(rows, open(S / "palz.json", "w"))
zl = np.concatenate([r["zl"] for r in rows.values()]); zp = np.concatenate([r["zp"] for r in rows.values()])
md = np.concatenate([r["med"] for r in rows.values()]); hot = np.concatenate([[l == "hotspot" for l in r["lab"]] for r in rows.values()])
print("modules", len(zl), "a15 hot", int(hot.sum()), "spearman", round(float(np.corrcoef(np.argsort(np.argsort(zl)), np.argsort(np.argsort(zp)))[0, 1]), 3))
for t in [4, 5, 6, 8, 10]:
    print(f"z>={t}: lum {int((zl >= t).sum())} (a15hot {int((hot & (zl >= t)).sum())})  pal {int((zp >= t).sum())} (a15hot {int((hot & (zp >= t)).sum())})"
          f"  pal-only(lum<6) {int(((zp >= t) & (zl < 6)).sum())}  pal-only not a15 {int(((zp >= t) & (zl < 6) & ~hot).sum())}")
tq = np.percentile(md, [25, 50, 75])
print("module brightness quartiles", tq.round(1))
for name, sel in [("a15 hot", hot), ("pal>=8 & lum<6", (zp >= 8) & (zl < 6)), ("lum>=8", zl >= 8), ("all", np.ones_like(hot))]:
    print(name, int(sel.sum()), "brightness quartile shares", np.histogram(md[sel], bins=[-1, *tq, 999])[0].round(0).tolist())
