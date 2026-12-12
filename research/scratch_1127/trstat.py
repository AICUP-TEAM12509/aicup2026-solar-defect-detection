import json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
from aicup_solar.causes import cause
TR = Path(r"D:\aicup-solar\data\9_16_train_set\extracted\9_16_train_set\train\IR\label")
per = []; cc = collections.Counter(); byc = collections.defaultdict(list)
for f in sorted(TR.glob("*.json")):
    d = json.load(open(f, encoding="utf-8")); sh = d["shapes"]
    hs = [s for s in sh if s["label"] == "hotspot"]; n = len(sh)
    cs = collections.Counter(cause("hotspot", s.get("reason") or "") for s in hs)
    per.append((f.stem, n, len(hs), dict(cs)))
    for c, v in cs.items(): byc[c].append((f.stem, v, n))
print("frames", len(per), "with hot", sum(p[2] > 0 for p in per), "total hot", sum(p[2] for p in per), "modules", sum(p[1] for p in per))
h = np.array([p[2] for p in per]); print("hot/frame dist", np.bincount(np.minimum(h, 10)))
for c, L in byc.items():
    v = np.array([x[1] for x in L]); print(c, "frames", len(L), "hot", v.sum(), "median/frame", np.median(v), "max", v.max(), "ex", [x[0] for x in sorted(L, key=lambda x: -x[1])[:6]])
