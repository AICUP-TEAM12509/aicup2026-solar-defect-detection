import json, numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, g8, g8pw, ga4, x1, a15 = (L(n) for n in ("gq", "g8", "g8pw", "ga4", "x1", "a15"))
X = {(r["k"], r["i"]): r for r in json.load(open("topx.json"))}
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
pal = sorted({k for k, _ in X})
for k in pal: assert len(gq[k]) == len(g8[k]) == len(g8pw[k])
out = [(k, i) for k in pal for i in range(len(gq[k])) if H(gq, k, i) and not H(g8, k, i)]
inn = [(k, i) for k in pal for i in range(len(gq[k])) if H(g8, k, i) and not H(gq, k, i)]
t = lambda s: [kk for kk in s if X[kk]["rel"] >= .98]
print("g8 swap: out", len(out), "out top", len(t(out)), "out top not hot in g8pw", sum(not H(g8pw, *kk) for kk in t(out)), "| in", len(inn), "in top", len(t(inn)), "in top still hot", sum(H(g8pw, *kk) for kk in t(inn)))
a4o = [(k, i) for k in pal for i in range(len(gq[k])) if H(gq, k, i) and not H(ga4, k, i)]
a4i = [(k, i) for k in pal for i in range(len(gq[k])) if H(ga4, k, i) and not H(gq, k, i)]
print("ga4 vs gq: out", len(a4o), "in", len(a4i), "| ga4-in not in g8:", sum(not H(g8, *kk) for kk in a4i), "top & not hot g8pw:", sum(X[kk]["rel"] >= .98 and not H(g8pw, *kk) for kk in a4i))
x1t = [kk for kk in X if H(x1, *kk) and not H(a15, *kk) and X[kk]["rel"] >= .98 and not H(g8pw, *kk)]
so = set(kk for kk in t(out) if not H(g8pw, *kk))
print("x1t", len(x1t), "overlap with swap-out-top", len(set(x1t) & so))
