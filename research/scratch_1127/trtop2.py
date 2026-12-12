"""Train IR (grey): among modules that reach the frame top (rel>=.98), what separates labelled hotspots?"""
import json, sys
from pathlib import Path
import numpy as np, cv2
R0 = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R0 / "scripts"))
from wp49_crack_views import TRAIN, read_grey
fr = json.load(open("D:/aicup-solar/runs/wp35/comp/frames.json", encoding="utf-8")); grp = {Path(f["image"]).stem: f["group"] for f in fr}
rows = []
for f in sorted((TRAIN / "train/IR/label").glob("*.json")):
    sh = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    if len(sh) < 5: continue
    I = read_grey(TRAIN / "train/IR/image" / (f.stem + ".jpg")).astype(np.float32)
    fmax = float(np.percentile(I[I > 0], 99.9))
    st = []
    for s in sh:
        m = np.zeros(I.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(s["points"])).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool); v = I[m] if m.any() else np.zeros(1)
        st.append((float(v.max()), float(np.median(v)), float(np.mean(v >= .98 * fmax)), int(m.sum())))
    meds = np.array([s[1] for s in st]); fm = float(np.median(meds)); fs = max(1.4826 * float(np.median(np.abs(meds - fm))), 1)
    for (mx, md, frac, a), s in zip(st, sh):
        rows.append(dict(g=grp.get(f.stem), k=f.stem, hot=s["label"] == "hotspot", rel=mx / fmax, medz=(md - fm) / fs, ct=(mx - md) / fmax, frac=frac, anyhot=any(t["label"] == "hotspot" for t in sh)))
json.dump(rows, open("trtop2.json", "w"))
def auc(p, n):
    p, n = np.asarray(p), np.asarray(n); return float(((p[:, None] > n[None]) + .5 * (p[:, None] == n[None])).mean()) if len(p) and len(n) else float("nan")
T = [r for r in rows if r["rel"] >= .98]
print("train modules", len(rows), "hot", sum(r["hot"] for r in rows), "| top", len(T), "top hot", sum(r["hot"] for r in T), "| top in frames with any hot", sum(r["anyhot"] for r in T))
Th = [r for r in T if r["anyhot"]]
for f in ("medz", "ct", "frac", "rel"):
    print(f"  AUC among top modules of hot frames, feature {f}: {auc([r[f] for r in Th if r['hot']], [r[f] for r in Th if not r['hot']]):.3f}",
          "| hot med", round(float(np.median([r[f] for r in Th if r['hot']])), 3), "non-hot med", round(float(np.median([r[f] for r in Th if not r['hot']])), 3))
for g in sorted({r["g"] for r in rows if r["g"]}):
    a = [r for r in rows if r["g"] == g]; t = [r for r in a if r["rel"] >= .98]
    print(g, "modules", len(a), "hot", sum(r["hot"] for r in a), "top", len(t), "top hot", sum(r["hot"] for r in t), "top frac of modules", round(len(t) / len(a), 3))
