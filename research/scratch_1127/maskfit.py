"""Geometry check against the black mask: test images are blacked out outside the union of GT polygons, so the
non-black mask approximates the GT union. Compare with the union of our (a15) polygons per frame."""
import json
from pathlib import Path
import numpy as np, cv2
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
a15 = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json").read_text(encoding="utf-8"))
cols = set(json.load(open("palz.json", encoding="utf-8")))
out = {}
for k, v in a15.items():
    im = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    M = (im.max(2) > 12).astype(np.uint8)
    M = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    U = np.zeros_like(M); ov = np.zeros(M.shape, np.int16)
    for o in v:
        t = np.zeros_like(M); cv2.fillPoly(t, [np.round(np.asarray(o["points"])).astype(np.int32)], 1); U |= t; ov += t
    inter = (M & U).sum(); uni = (M | U).sum()
    out[k] = dict(iou=float(inter / max(uni, 1)), miss=float((M & ~U.astype(bool)).sum() / max(M.sum(), 1)),
                  extra=float((U.astype(bool) & ~M.astype(bool)).sum() / max(U.sum(), 1)), overlap=float((ov > 1).sum() / max(U.sum(), 1)),
                  n=len(v), mod="EO" if "/EO/" in k else ("IRc" if k in cols else "IRg"))
json.dump(out, open("maskfit.json", "w"))
for m in ["EO", "IRc", "IRg"]:
    r = [x for x in out.values() if x["mod"] == m]
    a = lambda f: np.round(np.percentile([x[f] for x in r], [10, 50, 90]), 4)
    print(m, len(r), "IoU", a("iou"), "miss", a("miss"), "extra", a("extra"), "overlap", a("overlap"))
