"""Training grey IR blob z per group: recall at FPR .5/1/2% (thresholds from pooled training negatives), and how many
test grey modules pass the same thresholds.  Aggregates only."""
import json
import numpy as np
from collections import defaultdict
R = json.load(open("D:/aicup-solar/runs/wp12/train-blob-rows.json", encoding="utf-8"))
print("label values", sorted(set(r[2] for r in R)))
G = np.array([r[0] for r in R]); y = np.array([r[2] for r in R]) == 1; z = np.array([r[3] for r in R], float)
neg = np.sort(z[~y]); th = {f: neg[int((1 - f) * len(neg))] for f in (.005, .01, .02)}
print("pooled thresholds", {k: round(v, 2) for k, v in th.items()}, "n neg", len(neg), "n pos", y.sum())
for g in sorted(set(G)):
    s = G == g
    if y[s].sum() == 0: print(g, "no hotspots; FPR at thresholds", [round(float((z[s & ~y] >= t).mean()), 4) for t in th.values()]); continue
    print(g, "pos", int(y[s].sum()), "recall@FPR.5/1/2%", [round(float((z[s & y] >= t).mean()), 3) for t in th.values()],
          "own FPR", [round(float((z[s & ~y] >= t).mean()), 4) for t in th.values()])
T = json.load(open("D:/aicup-solar/runs/wp12/test-blob-scores.json", encoding="utf-8"))
tz = np.concatenate([np.array(v["z"], float) for k, v in T.items() if "/IR/" in k and not v["colour"]])
print("test grey modules", len(tz), "pass", {k: int((tz >= t).sum()) for k, t in th.items()}, "expected FP if train-like FPR", {k: round(k * len(tz)) for k in th})
