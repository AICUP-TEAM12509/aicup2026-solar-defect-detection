"""Internal split quality without labels: each module's area / median area of its 6 nearest modules, and aspect ratio
vs neighbours.  Test colour / grey (gdl) vs training IR OOF predictions vs training GT."""
import json, sys
from pathlib import Path
import numpy as np, cv2, shapely.wkb
B = json.load(open("D:/aicup-solar/runs/wp12/test-blob-scores.json", encoding="utf-8"))
g = json.load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gdl.json", encoding="utf-8"))
def stats(polys):
    if len(polys) < 7: return []
    R = [cv2.minAreaRect(np.asarray(p, np.float32)) for p in polys]; C = np.array([r[0] for r in R]); A = np.array([r[1][0] * r[1][1] for r in R])
    AR = np.array([max(r[1]) / max(min(r[1]), 1e-3) for r in R]); out = []
    for i in range(len(polys)):
        d = np.linalg.norm(C - C[i], axis=1); nb = np.argsort(d)[1:7]
        out.append((A[i] / np.median(A[nb]), AR[i] / np.median(AR[nb])))
    return out
acc = {"test colour": [], "test grey": [], "train OOF pred": [], "train GT": []}
for k, v in g.items():
    if "/IR/" not in k: continue
    acc["test colour" if B[k]["colour"] else "test grey"] += stats([o["points"] for o in v])
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
for s in d:
    if s["metadata"]["modality"] != "IR": continue
    pr = [np.asarray(shapely.wkb.loads(bytes.fromhex(o["wkb"])).exterior.coords)[:-1] for o in s["instances"] if o["label"] in ("solar_panel", "hotspot")]
    acc["train OOF pred"] += stats(pr)
    acc["train GT"] += stats([o["points"] for o in json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"] if len(o["points"]) >= 3])
for n, v in acc.items():
    v = np.array(v); a, r = v[:, 0], v[:, 1]
    print(f"{n:15s} n {len(v):6d} | area ratio <.7 {np.mean(a < .7):.3f} >1.4 {np.mean(a > 1.4):.3f} >1.7 {np.mean(a > 1.7):.3f} | aspect ratio dev>25% {np.mean(np.abs(np.log(r)) > np.log(1.25)):.3f} | IQR area {np.subtract(*np.percentile(a, [75, 25])):.3f}")
