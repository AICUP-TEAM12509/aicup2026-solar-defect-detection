"""OOF: push only the INTERNAL sides (another module beyond, judged from the black mask 2.5 px outside the PREDICTED
side) of every matched IR quad outward by delta px; report mean recall term (IoU x coverage) and precision-ish IoU per
group.  Label-free at test time: the outer/internal decision uses only the image mask and the predicted quad."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from shapely.geometry import Polygon
z = np.load("crn_IR.npz"); P, G, fr, grp, lab = z["P"].astype(float), z["G"].astype(float), z["frame"], z["grp"], z["lab"]
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
def sides(q):
    a = q; b = np.roll(q, -1, 0); u = b - a; L = np.linalg.norm(u, axis=1); u = u / L[:, None]; n = np.stack([u[:, 1], -u[:, 0]], 1)
    c = q.mean(0); n *= np.sign((((a + b) / 2 - c) * n).sum(1))[:, None]; return a, b, n
def grow(q, dl):
    a, b, n = sides(q); lines = [(n[k], n[k] @ a[k] + dl[k]) for k in range(4)]
    out = []
    for k in range(4):
        (n1, c1), (n2, c2) = lines[k - 1], lines[k]; out.append(np.linalg.solve(np.array([n1, n2]), [c1, c2]))
    return np.array(out)
INT = np.zeros((len(P), 4), bool)
for f in sorted(set(fr.tolist())):
    idx = np.where(fr == f)[0]
    bgr = cv2.imdecode(np.fromfile(d[f]["images"]["image"]["uri"].split(":", 1)[1], np.uint8), cv2.IMREAD_COLOR); fg = (bgr.max(2) > 10).astype(np.float32)
    for i in idx:
        a, b, n = sides(P[i])
        for k in range(4):
            ts = np.linspace(.25, .75, 7); pts = a[k] + ts[:, None] * (b[k] - a[k]) + 2.5 * n[k]
            v = cv2.remap(fg, pts[:, 0].astype(np.float32)[None], pts[:, 1].astype(np.float32)[None], cv2.INTER_NEAREST, borderValue=0)[0]
            INT[i, k] = v.mean() >= .7
np.save("ir_int.npy", INT)
def term(a, g):
    A, B = Polygon(a), Polygon(g)
    if not (A.is_valid and B.is_valid): return 0., 0.
    i = A.intersection(B).area; iou = i / A.union(B).area; return iou * i / B.area, iou * (i / A.area)
print("internal side share", INT.mean().round(3))
DL = [0, .1, .2, .3, .5, .75, 1.0]
res = np.zeros((len(DL), len(P), 2))
for j, dl in enumerate(DL):
    for i in range(len(P)):
        res[j, i] = term(grow(P[i], INT[i] * dl) if dl else P[i], G[i])
gs = sorted(set(grp.tolist())); h = lab == "hotspot"
for j, dl in enumerate(DL):
    print(f"delta {dl:4.2f} recall-term {res[j,:,0].mean():.4f} prec-term {res[j,:,1].mean():.4f} hotspot r {res[j,h,0].mean():.4f} | by group (recall-term - base):",
          " ".join(f"{g}:{(res[j, grp == g, 0].mean() - res[0, grp == g, 0].mean()) * 1e3:+.1f}" for g in gs))
