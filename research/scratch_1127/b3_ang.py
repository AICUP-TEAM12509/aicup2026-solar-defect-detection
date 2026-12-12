import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from pathlib import Path
from crn_data import order
IMG = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.load(open(S / f"{n}.json", encoding="utf-8"))
gsw, gin, gwr, gs, gw, ga, g8p, g8pw = (L(n) for n in ("gsw", "gin", "gwr", "gs", "gw", "ga", "g8p", "g8pw"))
def feat(q):
    q = order(np.array(q, float)); s = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
    return min(s[0], s[2]) / max(s[0], s[2]), min(s[1], s[3]) / max(s[1], s[3]), max(s) / min(s)  # opposite-side ratios (perspective), aspect
colour = {}
for k in gsw:
    if "/IR/" not in k: continue
    bgr = cv2.imdecode(np.fromfile(str(IMG / k), np.uint8), cv2.IMREAD_COLOR); colour[k] = np.abs(bgr[..., 0].astype(int) - bgr[..., 2]).mean() > 3
allf = np.array([feat(o["points"]) for k in gsw if "/IR/" in k and colour[k] for o in gsw[k]])
fr = np.array([np.median([feat(o["points"])[0] * feat(o["points"])[1] for o in gsw[k]]) for k in gsw if "/IR/" in k and colour[k]])
print("colour IR modules", len(allf), "opposite-side ratio TB pct 5/50/95", np.percentile(allf[:, 0], [5, 50, 95]).round(3), "LR", np.percentile(allf[:, 1], [5, 50, 95]).round(3), "aspect", np.percentile(allf[:, 2], [5, 50, 95]).round(2))
print("per-frame median perspective product pct 5/50/95", np.percentile(fr, [5, 50, 95]).round(3))
def pool(a, b): return [feat(a[k][i]["points"]) for k in a if "/IR/" in k and colour[k] for i, (x, y) in enumerate(zip(a[k], b[k])) if x["label"] == "hotspot" and y["label"] != "hotspot"]
for nm, a, b, lb in (("g8pw rm", g8p, g8pw, 0), ("gs rm", gw, gs, .10), ("gsw add", gsw, g8pw, .275), ("ga rm", gw, ga, .33), ("gin rm", gsw, gin, .386), ("gwr rm", gsw, gwr, .392)):
    f = np.array(pool(a, b)); print(f"{nm:8s} LB {lb:.3f} n {len(f)} persp TB {f[:,0].mean():.3f} LR {f[:,1].mean():.3f} aspect {f[:,2].mean():.2f}")
