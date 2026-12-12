"""Per-frame template anomaly for colour IR modules: warp each module to a canonical portrait rectangle, compare with the
pixelwise median module of the same frame. Inference uses only the single image (no labels, no cross-image fitting)."""
import json, sys
from pathlib import Path
import numpy as np, cv2
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
SUB = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
S = Path(__file__).parent
a15 = json.loads((SUB / "a15.json").read_text(encoding="utf-8"))
cols = json.load(open(S / "palz.json", encoding="utf-8"))
W, H = 24, 40
def canon(g, pts):
    rect = cv2.minAreaRect(np.asarray(pts, np.float32)); box = cv2.boxPoints(rect)
    # order: make long side vertical
    d01 = np.linalg.norm(box[1] - box[0]); d12 = np.linalg.norm(box[2] - box[1])
    if d01 > d12: box = np.roll(box, -1, 0)
    # box[0]->box[1] short side; map to portrait
    dst = np.float32([[0, H - 1], [0, 0], [W - 1, 0], [W - 1, H - 1]])
    M = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    c = cv2.warpPerspective(g, M, (W, H), flags=cv2.INTER_AREA)
    # canonical orientation: brighter half on top is arbitrary -> fold 180 deg ambiguity by choosing the orientation with
    # smaller distance to the frame template later; here return both
    return c, c[::-1, ::-1]
rows = []
for k in cols:
    img = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
    g = img[..., 2] * .299 + img[..., 1] * .587 + img[..., 0] * .114
    mods = a15[k]
    C = [canon(g, o["points"]) for o in mods]
    T = np.median(np.stack([c[0] for c in C]), 0)
    for _ in range(2):  # pick orientation closest to template, refit
        pick = [a if np.abs(a - T).mean() <= np.abs(b - T).mean() else b for a, b in C]
        T = np.median(np.stack(pick), 0)
    st = np.stack(pick); off = np.median(st.reshape(len(st), -1), 1)  # per-module level
    R = st - T[None]
    Rc = R - np.median(R.reshape(len(R), -1), 1)[:, None, None]  # remove whole-module shift
    s = np.median(np.abs(Rc)) * 1.4826 + 1e-3
    for j, o in enumerate(mods):
        r = Rc[j] / s; inner = r[2:-2, 2:-2]
        rows.append(dict(k=k, i=j, hot=o["label"] == "hotspot", p99=float(np.percentile(r, 99)), mx=float(inner.max()),
                         frac3=float((r > 3).mean()), frac5=float((r > 5).mean()), shift=float(np.median(R[j]) / s),
                         edge=float(np.r_[r[:, :3].ravel(), r[:, -3:].ravel()].mean() - r[:, 6:-6].mean())))
json.dump(rows, open(S / "tmpl.json", "w"))
hot = np.array([r["hot"] for r in rows])
print("modules", len(rows), "a15 hot", hot.sum())
from sklearn.metrics import roc_auc_score
for f in ["p99", "mx", "frac3", "frac5", "shift", "edge"]:
    v = np.array([r[f] for r in rows]); print(f, "AUC vs a15-hot %.3f" % roc_auc_score(hot, v))
