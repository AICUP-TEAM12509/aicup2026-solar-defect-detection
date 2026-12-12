"""WP59 on official training IR (GT module outlines, outside-module pixels blacked like test).  AP per group, and AP
among 'top' modules (module max >= 98% of frame max), the gate every test hotspot passes."""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.append(str(Path(__file__).resolve().parent))
from wp59_feat import frame_features
from sklearn.metrics import average_precision_score as AP
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
rows = []
for s in d:
    if s["metadata"]["modality"] != "IR": continue
    lp = Path(s["metadata"]["label_path"]); ip = lp.parent.parent / "image" / (lp.stem + ".jpg")
    img = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR)
    if img is None: continue
    sh = [o for o in json.load(open(lp, encoding="utf-8"))["shapes"] if len(o["points"]) >= 3]
    P = [np.asarray(o["points"], np.float32) for o in sh]
    fg = np.zeros(img.shape[:2], np.uint8)
    for p in P: cv2.fillPoly(fg, [np.round(p).astype(np.int32)], 1)
    fg = fg.astype(bool); T = img.astype(np.float32).mean(2)
    fmax = T[fg].max() if fg.any() else 1
    for o, p, f in zip(sh, P, frame_features(T, fg, P)):
        m = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        mx = T[m.astype(bool)].max() if m.any() else 0
        rows.append(dict(g=s["group_id"], y=o["label"] == "hotspot", rel=float(mx / max(fmax, 1)), **{k: f[k] for k in ("n_pk", "n_p95", "n_sh", "f_pk", "f_p95")}))
json.dump(rows, open("wp59_train.json", "w"))
y = np.array([r["y"] for r in rows]); G = np.array([r["g"] for r in rows]); top = np.array([r["rel"] for r in rows]) >= .98
print("modules", len(y), "hot", y.sum(), "top", top.sum(), "hot in top", (y & top).sum())
for f in ("n_pk", "n_p95", "n_sh", "f_pk", "f_p95"):
    v = np.nan_to_num(np.array([r[f] for r in rows], float), nan=-9)
    out = [f"{g}:{AP(y[G == g], v[G == g]):.2f}" for g in sorted(set(G)) if y[G == g].sum() >= 5]
    print(f"{f:6s} AP all {AP(y, v):.3f} | top {AP(y[top], v[top]):.3f} (base {y[top].mean():.3f}) | per group {' '.join(out)}")
