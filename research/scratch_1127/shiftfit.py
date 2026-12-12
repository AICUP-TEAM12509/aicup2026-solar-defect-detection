"""Is there a systematic sub-pixel offset/scale between our polygons and the black mask (≈GT union)?"""
import json, random
from pathlib import Path
import numpy as np, cv2
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
gw = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gw.json").read_text(encoding="utf-8"))
cols = set(json.load(open("palz.json", encoding="utf-8")))
U = 4
random.seed(0)
groups = {"EO": [], "IRc": [], "IRg": []}
for k in gw:
    groups["EO" if "/EO/" in k else ("IRc" if k in cols else "IRg")].append(k)
sh = np.arange(-1.0, 1.01, 0.25)
for g, ks in groups.items():
    ks = random.sample(ks, 40)
    acc = np.zeros((len(sh), len(sh))); acc_s = {}
    for k in ks:
        im = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
        M = (im.max(2) > 12).astype(np.uint8)
        M = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        MU = cv2.resize(M, None, fx=U, fy=U, interpolation=cv2.INTER_NEAREST).astype(bool)
        polys = [np.asarray(o["points"], float) for o in gw[k]]
        for i, dx in enumerate(sh):
            for j, dy in enumerate(sh):
                P = np.zeros(MU.shape, np.uint8)
                # pixel (c,r) of mask covers [c, c+1) in continuous coords; polygon coords assumed continuous
                for p in polys:
                    q = np.round((p + [dx, dy]) * U * 16).astype(np.int32)
                    cv2.fillPoly(P, [q], 1, lineType=cv2.LINE_8, shift=4)
                P = P.astype(bool)
                acc[i, j] += (P & MU).sum() / max((P | MU).sum(), 1)
    acc /= len(ks)
    i, j = np.unravel_index(acc.argmax(), acc.shape)
    c = np.searchsorted(sh, 0)
    print(g, "best dx,dy", sh[i], sh[j], "IoU", round(acc[i, j], 4), "at 0,0", round(acc[c, c], 4), "at +.5,+.5", round(acc[c + 2, c + 2], 4), "at -.5,-.5", round(acc[c - 2, c - 2], 4))
