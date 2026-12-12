"""Frame-level: do train colour frames without any hotspot exist, and can a frame feature spot them? Test side counts."""
import json, numpy as np, collections
from sklearn.metrics import roc_auc_score
T = json.load(open("trtop2.json"))
fr = collections.defaultdict(list)
for r in T: fr[(r["g"], r["k"])].append(r)
print("train frames", len(fr), "modules", len(T))
rows = []
for (g, k), v in fr.items():
    top = [r for r in v if r["rel"] >= .98]
    rows.append(dict(g=g, any=any(r["hot"] for r in v), n=len(v), ntop=len(top), ftop=len(top) / len(v),
                     mxrel=max(r["rel"] for r in v), mxct=max((r["ct"] for r in top), default=0), mxmedz=max((r["medz"] for r in top), default=0),
                     nhot=sum(r["hot"] for r in v)))
byg = collections.defaultdict(list)
for r in rows: byg[r["g"]].append(r)
for g in sorted(byg): v = byg[g]; print(g, "frames", len(v), "with hot", sum(r["any"] for r in v), "mean hot/frame(when any)", round(np.mean([r["nhot"] for r in v if r["any"]] or [0]), 2))
y = np.array([r["any"] for r in rows])
for f in ("ntop", "ftop", "mxrel", "mxct", "mxmedz", "n"):
    x = np.array([r[f] for r in rows]); print(f"frame AUC {f}: {roc_auc_score(y, x):.3f} | hot med {np.median(x[y]):.3f} cold med {np.median(x[~y]):.3f}")
# within groups that have both
for g in sorted(byg):
    v = byg[g]; yy = np.array([r["any"] for r in v])
    if 0 < yy.sum() < len(yy):
        print(g, {f: round(roc_auc_score(yy, [r[f] for r in v]), 3) for f in ("mxrel", "mxct", "ftop")})
