import json, sys, numpy as np
from sklearn.metrics import average_precision_score as AP
N = ["MByp", "MDiode", "MHot", "Open", "SByp", "SDiode", "SHot", "StrOpen", "StrRev"]
V = {N[c]: (lambda S, c=c: S[:, c]) for c in range(9)}
V["hot(2,6)"] = lambda S: S[:, [2, 6]].max(1); V["hot+diode"] = lambda S: S[:, [1, 2, 5, 6]].max(1); V["any"] = lambda S: S.max(1)
import sys
if 'test' not in sys.argv:
    tr = json.load(open("ts_train.json"))
    G = {}
    for d in tr.values():
        g = G.setdefault(d["group"], [[], []]); g[0] += d["scores"]; g[1] += d["labels"]
    print("train module AP (groups with positives); pooled")
    rows = []
    for name, f in V.items():
        out = []
        for gk in sorted(G):
            S, y = np.array(G[gk][0]).reshape(-1, 9), np.array(G[gk][1])
            if y.sum(): out.append(f"{gk}:{AP(y, f(S)):.3f}")
        S = np.concatenate([np.array(G[g][0]).reshape(-1, 9) for g in sorted(G)]); y = np.concatenate([G[g][1] for g in sorted(G)])
        print(f"{name:10s} pooled {AP(y, f(S)):.3f} nz {(f(S)>0).mean():.3f} | " + " ".join(out))
    print("positives per group", {g: int(sum(G[g][1])) for g in sorted(G)}, "modules", {g: len(G[g][1]) for g in sorted(G)})
te = json.load(open("ts_test.json"))["scores"]
g8 = json.load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\g8.json", encoding="utf-8"))
pal = set(json.load(open("palz.json", encoding="utf-8")))
for name in ["SHot", "MHot", "hot(2,6)", "hot+diode", "any"]:
    f = V[name]
    for part, keys in [("grey", [k for k in te if k not in pal]), ("colour", [k for k in te if k in pal])]:
        S = np.concatenate([np.array(te[k]).reshape(-1, 9) for k in keys]); h = np.array([o["label"] == "hotspot" for k in keys for o in g8[k]])
        s = f(S); msg = []
        for t in [.05, .1, .2, .3, .5]:
            m = s > t; msg.append(f">{t}: n{m.sum()} inG8 {h[m].mean() if m.sum() else 0:.2f} new{(m & ~h).sum()}")
        print(f"{name:9s} {part:6s} g8hot {h.sum()} g8hot>0.1 {(s[h]>.1).mean():.2f} | " + " | ".join(msg))
