import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from shapely.geometry import Polygon
from crn_data import order, CAN
S = r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions"
L = lambda n: json.load(open(S + "\\" + n + ".json", encoding="utf-8"))
gsw, gce = L("gsw"), L("gce")
def stats(tag, M):
    M = np.array(M); r = M - M.mean(1, keepdims=True); rel = np.abs(r).max((1, 2))
    # shape components: width change (R-L), height change (B-T) as fraction of side
    print(tag, "n", len(M), "|resid|max px pct50/90/99", np.percentile(rel, [50, 90, 99]).round(2), "mean resid per corner", r.mean(0).round(2).tolist())
for lo, hi in ((40, 80), (80, 160), (160, 1e9)):
    T = []
    for k in gsw:
        if "/EO/" not in k: continue
        for o, o2 in zip(gsw[k], gce[k]):
            q0 = order(np.array(o["points"], float)); s = np.sqrt(abs(Polygon(q0).area))
            if lo <= s < hi: T.append((np.array(o2["points"]) - q0) / s * 100)
    stats(f"TEST {lo}-{hi} (pct of side)", T)
z = np.load("crn_EO.npz"); P = z["P"]; off = np.load("crn_EO_oofpred.npy").reshape(-1, 4, 2)
for lo, hi in ((40, 80), (80, 160), (160, 1e9)):
    O = []
    for i in range(0, len(P), 2):
        s = np.sqrt(abs(Polygon(P[i]).area))
        if not (lo <= s < hi): continue
        H = np.linalg.inv(cv2.getPerspectiveTransform(P[i].astype(np.float32), CAN.astype(np.float32)))
        q2 = cv2.perspectiveTransform((CAN + off[i])[None].astype(np.float64), H)[0]; O.append((q2 - P[i]) / s * 100)
    stats(f"OOF  {lo}-{hi} (pct of side)", O)
