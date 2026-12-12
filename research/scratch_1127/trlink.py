"""Feasibility: do test EO frames geometrically overlap training EO frames (same site/flight)?
If yes, training GT labels can be carried to test modules (crack positives + crack negatives)."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
import cv2
import numpy as np
from shapely.geometry import Polygon
from wp49_crack_views import read_grey, TRAIN, TEST

MOD = sys.argv[2] if len(sys.argv) > 2 else "EO"
base = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
te_keys = sorted(k for k in base if f"/{MOD}/" in k)
lab_dir = TRAIN / f"train/{MOD}/label"
tr = {f.stem: [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
      for f in sorted(lab_dir.glob("*.json"))}
trp = {k: [Polygon(s["points"]).buffer(0) for s in v] for k, v in tr.items()}
W, Hh = (1920, 1080) if MOD == "EO" else (640, 512)
sz = (960, 540) if MOD == "EO" else (640, 512)
sc = W / sz[0]
im_te = {k: read_grey(TEST / k) for k in te_keys}
im_tr = {k: read_grey(TRAIN / f"train/{MOD}/image" / (k + ".jpg")) for k in tr}
# skip colour test IR
if MOD == "IR":
    keep = []
    for k in te_keys:
        v = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
        if float(np.abs(v.astype(np.int16) - v.mean(2, keepdims=True)).mean()) < 3:
            keep.append(k)
    te_keys = keep


def thumb(im):
    t = cv2.resize(im, (48, 27)).astype(np.float32).ravel()
    t -= t.mean(); return t / (np.linalg.norm(t) + 1e-6)


trk = sorted(im_tr)
A = np.stack([thumb(im_te[k]) for k in te_keys]); B = np.stack([thumb(im_tr[k]) for k in trk])
S = A @ B.T
orb = cv2.ORB_create(3000)
kd_te = {k: orb.detectAndCompute(cv2.resize(im_te[k], sz), None) for k in te_keys}
kd_tr = {k: orb.detectAndCompute(cv2.resize(im_tr[k], sz), None) for k in trk}
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
TOPK = int(sys.argv[3]) if len(sys.argv) > 3 else 12
links = []
for i, ka in enumerate(te_keys):
    if kd_te[ka][1] is None:
        continue
    for j in np.argsort(-S[i])[:TOPK]:
        kb = trk[j]
        if kd_tr[kb][1] is None:
            continue
        m = [q[0] for q in bf.knnMatch(kd_te[ka][1], kd_tr[kb][1], k=2) if len(q) == 2 and q[0].distance < .75 * q[1].distance]
        if len(m) < 20:
            continue
        P = np.float32([kd_te[ka][0][x.queryIdx].pt for x in m]) * sc
        Q = np.float32([kd_tr[kb][0][x.trainIdx].pt for x in m]) * sc
        H, mask = cv2.findHomography(P, Q, cv2.RANSAC, 8.0)
        if H is None or mask.sum() < 60:
            continue
        links.append((ka, kb, H, int(mask.sum())))
print("links", len(links), "test frames linked", len({a for a, _, _, _ in links}), "/", len(te_keys))

te_polys = {k: [Polygon(o["points"]).buffer(0) for o in base[k]] for k in te_keys}
votes = defaultdict(Counter)   # (te key, i) -> train label counts (IoU-verified)
iou_hist = []
grp_frames = Counter()
for ka, kb, H, ninl in links:
    for i, o in enumerate(base[ka]):
        pts = cv2.perspectiveTransform(np.asarray(o["points"], np.float32)[None], H)[0]
        c = pts.mean(0)
        if not (0 <= c[0] < W and 0 <= c[1] < Hh):
            continue
        pp = Polygon(pts).buffer(0)
        best, bj = 0, None
        for j, q in enumerate(trp[kb]):
            if q.intersects(pp):
                u = pp.intersection(q).area / (pp.union(q).area + 1e-9)
                if u > best:
                    best, bj = u, j
        iou_hist.append(best)
        if bj is not None and best >= .5:
            votes[(ka, i)][tr[kb][bj]["label"]] += 1
print("projected module IoU pct", np.percentile(iou_hist, [10, 25, 50, 75, 90]).round(3).tolist() if iou_hist else None)
cov = len(votes)
print("test modules covered (IoU>=.5)", cov, "of", sum(len(base[k]) for k in te_keys))
st = Counter()
for (k, i), c in votes.items():
    pred = base[k][i]["label"]
    lab = c.most_common(1)[0][0]
    st[f"pred={pred} train={lab}"] += 1
for s, n in sorted(st.items()):
    print(s, n)
anom = "crack" if MOD == "EO" else "hotspot"
cand = [(k, i, dict(c)) for (k, i), c in votes.items() if c.get(anom)]
print(f"modules with any train {anom} vote", len(cand))
for k, i, c in cand[:40]:
    print(" ", Path(k).stem, i, base[k][i]["label"], c)
json.dump([[k, i, dict(c)] for (k, i), c in votes.items()], open(Path(__file__).with_name(f"trlink_{MOD}.json"), "w"))
