import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shapely.geometry import Polygon
z = np.load("crn_IR.npz"); P, G, fr, lab, grp = z["P"].astype(float), z["G"].astype(float), z["frame"], z["lab"], z["grp"]
def rt(a, g):
    A, B = Polygon(a), Polygon(g)
    if not (A.is_valid and B.is_valid): return 0., 0.
    i = A.intersection(B).area; iou = i / A.union(B).area; return iou, iou * i / B.area
s = np.sqrt(np.abs([Polygon(p).area for p in P]))
print("IR matched n", len(P), "frames", len(set(fr)), "hotspot n", (lab == "hotspot").sum(), "size pct", np.percentile(s, [10, 50, 90]).round(0))
E = (G - P)  # per corner error
var = {}
# oracle variants (leave-one-out within frame so a quad never sees its own GT)
T_loo = np.zeros_like(P); C_loo = np.zeros_like(P)
for f in set(fr.tolist()):
    m = np.where(fr == f)[0]
    if len(m) < 2: continue
    tm = E[m].mean(1)               # (k,2) per-quad translation
    cm = E[m]                        # per-corner
    for j, i in enumerate(m):
        o = np.delete(np.arange(len(m)), j)
        T_loo[i] = tm[o].mean(0)
        C_loo[i] = cm[o].mean(0)
multi = np.array([(fr == f).sum() >= 2 for f in fr])
for name, Q in (("base", P), ("frame-translation LOO", P + T_loo[:, None, :] if T_loo.ndim == 2 else P + T_loo), ("frame-per-corner LOO", P + C_loo), ("self translation (upper)", P + E.mean(1, keepdims=True))):
    if name.startswith("frame-translation"):
        Q = P + np.array([T_loo[i].mean(0) if T_loo[i].ndim > 1 else T_loo[i] for i in range(len(P))])[:, None, :] * 0 + T_loo
    R = np.array([rt(Q[i], G[i]) for i in range(len(P))])
    h = lab == "hotspot"
    print(f"{name:28s} IoU {R[multi,0].mean():.4f} recall-term {R[multi,1].mean():.4f} | hotspot IoU {R[multi&h,0].mean():.4f} term {R[multi&h,1].mean():.4f}")
print("mean |E| per-quad translation px", np.abs(E.mean(1)).mean(0).round(3), "| within-frame std of translation", np.mean([E[fr == f].mean(1).std(0) for f in set(fr.tolist()) if (fr == f).sum() >= 3], 0).round(3))
