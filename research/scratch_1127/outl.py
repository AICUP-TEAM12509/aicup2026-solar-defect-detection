import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shapely.geometry import Polygon
from crn_data import order
S = r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions"
L = lambda n: json.load(open(S + "\\" + n + ".json", encoding="utf-8"))
gsw, gce = L("gsw"), L("gce")
BINS = [25, 40, 80, 160, 1e9]; R = {b: [] for b in BINS[:-1]}
for k in gsw:
    if "/EO/" not in k: continue
    for o, o2 in zip(gsw[k], gce[k]):
        q0 = order(np.array(o["points"], float)); s = np.sqrt(abs(Polygon(q0).area))
        if s < 25: continue
        b = [x for x in BINS[:-1] if x <= s][-1]
        dn = np.array(o2["points"]) - q0; r = dn - dn.mean(0); R[b].append((np.abs(dn).max(), np.abs(r).max(), np.abs(dn).max() / s, o["label"]))
for b, v in R.items():
    a = np.array([x[:3] for x in v], float)
    print(b, "n", len(a), "max|move| px pct50/99/max", np.percentile(a[:, 0], [50, 99, 100]).round(2), "| >2px", (a[:, 0] > 2).sum(), ">3px", (a[:, 0] > 3).sum(), "| rel>3%", (a[:, 2] > .03).sum(), "| crack>2px", sum(1 for x in v if x[3] == "crack" and x[0] > 2))
# OOF reference: CNN canonical -> image move magnitude distribution on matched train quads
z = np.load("crn_EO.npz"); P = z["P"]; off = np.load("crn_EO_oofpred.npy").reshape(-1, 4, 2)
import cv2
from crn_data import CAN
m = []
for i in range(0, len(P), 2):
    H = np.linalg.inv(cv2.getPerspectiveTransform(P[i].astype(np.float32), CAN.astype(np.float32)))
    q2 = cv2.perspectiveTransform((CAN + off[i])[None].astype(np.float64), H)[0]; s = np.sqrt(abs(Polygon(P[i]).area))
    m.append((np.abs(q2 - P[i]).max(), s))
m = np.array(m)
for lo, hi in ((25, 40), (40, 80), (80, 160), (160, 1e9)):
    sel = (m[:, 1] >= lo) & (m[:, 1] < hi); print("OOF", lo, "n", sel.sum(), "max|move| pct50/99/max", np.percentile(m[sel, 0], [50, 99, 100]).round(2), ">2px", (m[sel, 0] > 2).sum())
