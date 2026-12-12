"""Colour-IR modules that are uniformly warmer than their neighbours (whole module, or one third = one bypass-diode
string), which the peak/blob residual method cannot see. Counts + overlap with a15 hotspots and with o1's official
additions (precision ~3% on LB)."""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

S = Path(__file__).parent
SUB = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
a15 = json.loads((SUB / "a15.json").read_text(encoding="utf-8"))
o1 = json.loads((SUB / "o1.json").read_text(encoding="utf-8"))
cols = json.loads((S / "col/cols.json").read_text())
rows = []
for k in cols:
    im = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    L = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ms = a15[k]
    feats = []
    for o in ms:
        P = np.asarray(o["points"], np.float32)
        m = np.zeros(L.shape, np.uint8); cv2.fillPoly(m, [P.astype(np.int32)], 1)
        ys, xs = np.nonzero(m)
        if len(xs) < 30:
            feats.append(None); continue
        v = L[ys, xs]
        (cx, cy), (w, h), ang = cv2.minAreaRect(P)
        # short axis direction
        t = np.deg2rad(ang)
        ax = np.array([np.cos(t), np.sin(t)]) if w < h else np.array([-np.sin(t), np.cos(t)])
        pr = (xs - cx) * ax[0] + (ys - cy) * ax[1]
        q = np.quantile(pr, [1 / 3, 2 / 3])
        th = [v[pr < q[0]], v[(pr >= q[0]) & (pr < q[1])], v[pr >= q[1]]]
        tm = [float(np.median(x)) if len(x) else 0 for x in th]
        feats.append(dict(c=(cx, cy), med=float(np.median(v)), tmax=max(tm), tmin=min(tm), tmid=sorted(tm)[1],
                          p95=float(np.percentile(v, 95))))
    ok = [i for i, f in enumerate(feats) if f]
    C = np.array([feats[i]["c"] for i in ok])
    med = np.array([feats[i]["med"] for i in ok])
    tmax = np.array([feats[i]["tmax"] for i in ok])
    tsec = np.array([feats[i]["tmid"] for i in ok])
    D = np.linalg.norm(C[:, None] - C[None], axis=2); np.fill_diagonal(D, 1e9)
    nb = np.argsort(D, 1)[:, :8]
    loc = np.median(med[nb], 1)
    r_mod = med - loc                     # whole module warmer than neighbours
    r_str = tmax - tsec                   # one third warmer than the rest of the module
    r_str_nb = tmax - np.median(tmax[nb], 1)
    def z(x):
        mad = np.median(np.abs(x - np.median(x))) * 1.4826 + 1e-6
        return (x - np.median(x)) / mad
    zm, zs, zsn = z(r_mod), z(r_str), z(r_str_nb)
    for j, i in enumerate(ok):
        rows.append(dict(k=k, i=i, zm=float(zm[j]), zs=float(zs[j]), zsn=float(zsn[j]), rm=float(r_mod[j]), rs=float(r_str[j]),
                         a15=a15[k][i]["label"], off=(o1[k][i]["label"] == "hotspot" and a15[k][i]["label"] != "hotspot")))
json.dump(rows, open(S / "warm.json", "w"))
print("modules", len(rows), "a15 hot", sum(r["a15"] == "hotspot" for r in rows), "official added", sum(r["off"] for r in rows))
for f in ["zm", "zs", "zsn"]:
    for t in [3, 4, 6, 8]:
        sel = [r for r in rows if r[f] >= t]
        print(f, ">=", t, "n", len(sel), "a15hot", sum(r["a15"] == "hotspot" for r in sel), "offadd", sum(r["off"] for r in sel))
both = [r for r in rows if r["zm"] >= 4 and r["zsn"] >= 4]
print("zm>=4 & zsn>=4", len(both), "a15hot", sum(r["a15"] == "hotspot" for r in both))
print("frames with any zm>=6", len({r['k'] for r in rows if r['zm'] >= 6}))
