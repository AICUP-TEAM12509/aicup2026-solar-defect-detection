"""Train IR (grey): is a labelled hotspot module the frame's hottest place? module max vs frame max (inside the label union)."""
import json, sys
from pathlib import Path
import numpy as np, cv2
R0 = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R0 / "scripts"))
from wp49_crack_views import TRAIN, read_grey
fr = json.load(open("D:/aicup-solar/runs/wp35/comp/frames.json", encoding="utf-8")); grp = {Path(f["image"]).stem: f["group"] for f in fr}
rows = []
for f in sorted((TRAIN / "train/IR/label").glob("*.json")):
    sh = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    if len(sh) < 5 or not any(s["label"] == "hotspot" for s in sh): continue
    I = read_grey(TRAIN / "train/IR/image" / (f.stem + ".jpg")).astype(np.float32)
    U = np.zeros(I.shape, np.uint8); mx = []
    for s in sh:
        m = np.zeros(I.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(s["points"])).astype(np.int32)], 1); U |= m
        m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool); mx.append(float(I[m].max()) if m.any() else 0.)
    fmax = float(np.percentile(I[U.astype(bool)], 99.9)); gmax = float(I[U.astype(bool)].max()); mx = np.array(mx)
    for i, s in enumerate(sh):
        rows.append(dict(g=grp.get(f.stem), hot=s["label"] == "hotspot", rel=mx[i] / fmax, top=mx[i] >= gmax - 5, rank=int((mx > mx[i]).sum())))
import collections
for g in sorted({r["g"] for r in rows}):
    H = [r for r in rows if r["g"] == g and r["hot"]]; N = [r for r in rows if r["g"] == g and not r["hot"]]
    print(g, "hot", len(H), "| hot within 5 of frame max", round(np.mean([r["top"] for r in H]), 2), "rel>=.98", round(np.mean([r["rel"] >= .98 for r in H]), 2),
          "rank0", round(np.mean([r["rank"] == 0 for r in H]), 2), "| non-hot within 5", round(np.mean([r["top"] for r in N]), 3))
