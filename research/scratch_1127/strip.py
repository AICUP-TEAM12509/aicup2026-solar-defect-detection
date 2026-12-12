"""Bypass-diode strip score for colour IR modules (a15 geometry): warp to canonical portrait 24x48 on the palette
temperature index; split the short axis into thirds; strip = (warmest third - median of thirds), uniformity = fraction
of rows along the long axis where that third is the warmest. Normalised by the frame's robust spread. Single-image."""
import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "scripts"))
from wp37_warm_module import temperature_index
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
a15 = json.loads((R / "submissions" / "a15.json").read_text(encoding="utf-8"))
cols = json.load(open("palz.json", encoding="utf-8"))
W, H = 25, 48
def canon(g, pts):
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(pts, np.float32)))
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]): box = np.roll(box, -1, 0)
    M = cv2.getPerspectiveTransform(box.astype(np.float32), np.float32([[0, H - 1], [0, 0], [W - 1, 0], [W - 1, H - 1]]))
    return cv2.warpPerspective(g, M, (W, H), flags=cv2.INTER_AREA)
rows = []
for k in cols:
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    idx = temperature_index(bgr, curve).astype(np.float32)
    feats = []
    for o in a15[k]:
        c = canon(idx, o["points"])[3:-3, 2:-2]  # trim border -> 21 cols
        t = np.stack([c[:, :7], c[:, 7:14], c[:, 14:]], 0)  # thirds 7/7/7
        rm = np.median(t, 2)  # 3 x rows
        med = np.median(rm, 0)
        j = int(np.argmax(np.median(rm, 1)))
        d = np.median(rm[j] - med)
        uni = float((np.argmax(rm, 0) == j).mean())
        feats.append((d, uni, j, float(np.median(c)), float(np.percentile(c, 99) - np.median(c))))
    F = np.array(feats)
    s = np.median(np.abs(F[:, 0] - np.median(F[:, 0]))) * 1.4826 + 1e-3
    lvl = F[:, 3]; ls = np.median(np.abs(lvl - np.median(lvl))) * 1.4826 + 1e-3
    for i, (d, uni, j, m, pk) in enumerate(feats):
        rows.append(dict(k=k, i=i, hot=a15[k][i]["label"] == "hotspot", sz=float((d - np.median(F[:, 0])) / s), uni=uni, third=j,
                         lz=float((m - np.median(lvl)) / ls), pk=pk))
json.dump(rows, open("strip.json", "w"))
from sklearn.metrics import roc_auc_score
h = np.array([r["hot"] for r in rows]); sz = np.array([r["sz"] for r in rows]); u = np.array([r["uni"] for r in rows])
print("AUC strip z vs a15 hot %.3f" % roc_auc_score(h, sz), "uni %.3f" % roc_auc_score(h, u))
for t in [3, 5, 8]:
    m = (sz >= t) & (u >= .7); print(f"sz>={t}&uni>=.7: n={m.sum()} of which a15 hot {h[m].sum()} side-thirds {sum(rows[i]['third']!=1 for i in np.where(m)[0])}")
