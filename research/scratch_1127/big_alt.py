import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from shapely.geometry import Polygon
from crn_data import CAN
z = np.load("crn_EO.npz"); P, G, lab, grp = z["P"].astype(float), z["G"].astype(float), z["lab"], z["grp"]; off = np.load("crn_EO_oofpred.npy").reshape(-1, 4, 2)
s = np.sqrt(np.abs([Polygon(p).area for p in P]))
def term(a, g):
    A, B = Polygon(a), Polygon(g)
    if not (A.is_valid and B.is_valid): return 0.
    i = A.intersection(B).area; iou = i / A.union(B).area; return iou * i / B.area
def cnn(i, a=1.):
    H = np.linalg.inv(cv2.getPerspectiveTransform(P[i].astype(np.float32), CAN.astype(np.float32)))
    return cv2.perspectiveTransform((CAN + a * off[i])[None].astype(np.float64), H)[0]
BB = ((25, 40), (40, 80), (80, 160)) if "small" in sys.argv else ((160, 250), (250, 400), (400, 1e9), (250, 1e9))
for lo, hi in BB:
    m = (s >= lo) & (s < hi); idx = np.where(m)[0]
    # LOGO constant, estimated within this bin and within all >=80 (what gbe used)
    res = {k: [] for k in ("base", "constLOGO_bin", "constLOGO_80+" if "small" not in sys.argv else "constLOGO_80+", "cnn", "cnn.5", "cnn shape only")}
    m80 = m if "small" in sys.argv else (s >= 80)
    for i in idx:
        ob = m & (grp != grp[i]); o8 = m80 & (grp != grp[i])
        cb = (P[ob] - G[ob]).mean(0) if ob.sum() else np.zeros((4, 2)); c8 = (P[o8] - G[o8]).mean(0) if o8.sum() else np.zeros((4, 2)); q = cnn(i); dn = q - P[i]
        res["base"].append(term(P[i], G[i])); res["constLOGO_bin"].append(term(P[i] - cb, G[i])); res["constLOGO_80+" if "small" not in sys.argv else "constLOGO_80+"].append(term(P[i] - c8, G[i]))
        res["cnn"].append(term(q, G[i])); res["cnn.5"].append(term(cnn(i, .5), G[i])); res["cnn shape only"].append(term(P[i] - c8.mean(0) + (dn - dn.mean(0)), G[i]))
    print(f"{lo}-{hi} n {len(idx)} crack {(lab[idx]=='crack').sum()} groups {len(set(grp[idx]))} |", " ".join(f"{k} {np.mean(v):.4f}" for k, v in res.items()))
    cr = lab[idx] == "crack"
    if cr.sum(): print("   crack only:", " ".join(f"{k} {np.mean(np.array(v)[cr]):.4f}" for k, v in res.items()))
    # per-group consistency of cnn vs constant
    gs = sorted(set(grp[idx])); print("   cnn - const80 by group:", {g: round(float(np.mean(np.array(res['cnn'])[grp[idx]==g]) - np.mean(np.array(res['constLOGO_80+'])[grp[idx]==g])), 4) for g in gs if (grp[idx]==g).sum() >= 30})
