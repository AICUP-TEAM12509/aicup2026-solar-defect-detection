import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from shapely.geometry import Polygon
from crn_data import CAN
z = np.load("crn_EO.npz"); P, G, lab, grp = z["P"], z["G"], z["lab"], z["grp"]; off = np.load("crn_EO_oofpred.npy").reshape(-1, 4, 2)
def term(a, g):
    A, B = Polygon(a), Polygon(g)
    if not A.is_valid or not B.is_valid: return 0, 0
    i = A.intersection(B).area; u = A.union(B).area; iou = i / u; return iou, iou * i / B.area
rows = []
for i in range(len(P)):
    s = np.sqrt(abs(Polygon(P[i]).area))
    H = np.linalg.inv(cv2.getPerspectiveTransform(P[i].astype(np.float32), CAN.astype(np.float32)))
    q2 = cv2.perspectiveTransform((CAN + off[i])[None].astype(np.float64), H)[0]
    rows.append((s, *term(P[i], G[i]), *term(q2, G[i]), lab[i] == "crack", np.abs(q2 - G[i]).max(), np.abs(P[i] - G[i]).max()))
R = np.array(rows, float)
for lo, hi in ((25, 40), (40, 80), (80, 160), (160, 250), (250, 400), (400, 1e9)):
    m = (R[:, 0] >= lo) & (R[:, 0] < hi)
    if m.sum() == 0: continue
    print(f"{lo}-{hi} n {m.sum():5d} crack {int(R[m, 5].sum()):3d} | IoU base {R[m,1].mean():.4f} cnn {R[m,3].mean():.4f} | recall-term base {R[m,2].mean():.4f} cnn {R[m,4].mean():.4f} | max corner err px base p50 {np.median(R[m,7]):.2f} cnn {np.median(R[m,6]):.2f}")
c = R[:, 5] == 1
print("CRACK all n", c.sum(), "IoU base", R[c, 1].mean().round(4), "cnn", R[c, 3].mean().round(4), "recall-term base", R[c, 2].mean().round(4), "cnn", R[c, 4].mean().round(4), "sizes pct", np.percentile(R[c, 0], [10, 50, 90]).round(0))
