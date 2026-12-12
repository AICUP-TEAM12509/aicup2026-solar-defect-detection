"""Per-size-bin comparison of the CNN's image-space corner moves: OOF (crn_EO_oofpred) vs test (gce - gsw)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from shapely.geometry import Polygon
from crn_data import order, CAN
BINS = [0, 25, 40, 80, 160, 1e9]
z = np.load("crn_EO.npz"); P, G = z["P"], z["G"]; off = np.load("crn_EO_oofpred.npy").reshape(-1, 4, 2)
def rows(pairs):
    out = []
    for q, q2 in pairs:
        L = np.sqrt(abs(Polygon(q).area)); out.append((L, *(q2 - q).ravel()))
    return np.array(out)
oof = []
for i in range(0, len(P), 3):
    H = np.linalg.inv(cv2.getPerspectiveTransform(P[i].astype(np.float32), CAN.astype(np.float32)))
    oof.append((P[i].astype(float), cv2.perspectiveTransform((CAN + off[i])[None].astype(np.float64), H)[0]))
true = rows([(P[i].astype(float), G[i].astype(float)) for i in range(0, len(P), 3)])
oof = rows(oof)
S = r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions"
a = json.load(open(S + r"\gsw.json", encoding="utf-8")); b = json.load(open(S + r"\gce.json", encoding="utf-8"))
tst = rows([(order(np.array(o["points"], float)), np.array(o2["points"], float)) for k in a if "/EO/" in k for o, o2 in zip(a[k], b[k]) if o["points"] != o2["points"]])
nm = ["TLx", "TLy", "TRx", "TRy", "BRx", "BRy", "BLx", "BLy"]
for lo, hi in zip(BINS[:-1], BINS[1:]):
    print(f"side {lo}-{hi}")
    for tag, A in (("GT-P", true), ("cnnOOF", oof), ("cnnTEST", tst)):
        s = (A[:, 0] >= lo) & (A[:, 0] < hi)
        if s.sum() < 30: print(f"  {tag:8s} n={s.sum()}"); continue
        print(f"  {tag:8s} n={s.sum():6d} mean", " ".join(f"{x:+.2f}" for x in A[s, 1:].mean(0)), "| |d| p90", np.percentile(np.abs(A[s, 1:]), 90).round(2))
