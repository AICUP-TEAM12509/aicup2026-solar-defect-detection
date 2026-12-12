import json, numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, gw, a15, x1, x2, vb2, vh, g8p, g8 = L("gq"), L("gw"), L("a15"), L("x1"), L("x2"), L("vb2"), L("vh"), L("g8p"), L("g8")
for k in json.load(open("palz.json")):
    assert len(gq[k]) == len(g8p[k]) and all(a["points"] == b["points"] for a, b in zip(gq[k], g8p[k])), k
F = json.load(open("feat2.json")); E = {(r["k"], r["i"]): r for r in json.load(open("edgefeat.json"))}
d2 = json.load(open("D:/aicup-solar/runs/wp46/test-obj-det.json", encoding="utf-8"))
m4c = json.load(open("D:/aicup-solar/runs/wp29c/mean-4.json", encoding="utf-8"))
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
ok = [r for r in F if "pk" in r]
P = lambda f: np.array([bool(f(r["k"], r["i"])) for r in ok])
a2 = np.array([d2[r["k"]][r["i"]] for r in ok])
m4 = np.array([m4c[r["k"]]["det"][r["i"]] if len(m4c[r["k"]]["det"]) == len(gq[r["k"]]) else np.nan for r in ok])
a15h = P(lambda k, i: H(a15, k, i)); hw = P(lambda k, i: H(gw, k, i) and not H(a15, k, i))
sx = np.array([E[(r["k"], r["i"])]["sx"] if E[(r["k"], r["i"])]["sx"] is not None else np.nan for r in ok])
g8ph = P(lambda k, i: H(g8p, k, i))
pools = {"x2 3.5": P(lambda k, i: H(x2, k, i) and not H(a15, k, i)), "gsR 10": a15h & (m4 < .15) & (a2 >= .15), "hwI 17": hw & (sx < .75),
         "x1 21.5": P(lambda k, i: H(x1, k, i) and not H(a15, k, i)), "hwE 29": hw & (sx >= .75), "vhR 32": P(lambda k, i: H(vb2, k, i) and not H(vh, k, i)),
         "aband 33": a15h & (a2 >= .15) & (a2 < .25), "a15 42": a15h}
prec = np.array([3.5, 10, 17, 21.5, 29, 32, 33, 42])
rank = lambda a: np.argsort(np.argsort(a))
print("pool sizes", {p: int(m.sum()) for p, m in pools.items()}, "g8p hot colour", int(g8ph.sum()))
key = [(r["k"], r["i"]) for r in ok]
cat = lambda e: None if e["sx"] is None else ("corner" if e["sx"] >= .75 and e["ly"] >= .75 else "long-side" if e["sx"] >= .75 else "short-end" if e["ly"] >= .75 else "interior")
ly_bins = lambda e: None if e["ly"] is None else min(int(e["ly"] * 4), 3)
print("pools", list(pools))
for c in ("interior", "long-side", "short-end", "corner"):
    v = [np.mean([cat(E[kk]) == c for kk, b in zip(key, m) if b and cat(E[kk])]) for m in pools.values()]
    print(f"{c:10s} rho {np.corrcoef(rank(v), rank(prec))[0,1]:+.2f} |", " ".join(f"{x:6.2f}" for x in v))
for q in range(4):
    v = [np.mean([ly_bins(E[kk]) == q for kk, b in zip(key, m) if b and E[kk]["ly"] is not None]) for m in pools.values()]
    print(f"ly bin {q}   rho {np.corrcoef(rank(v), rank(prec))[0,1]:+.2f} |", " ".join(f"{x:6.2f}" for x in v))
v = [np.median([E[kk]["ct"] for kk, b in zip(key, m) if b and E[kk]["ct"] is not None]) for m in pools.values()]
print(f"contrast   rho {np.corrcoef(rank(v), rank(prec))[0,1]:+.2f} |", " ".join(f"{x:6.1f}" for x in v))
allm = np.ones(len(key), bool)
for nm, m in (("g8p hot", g8ph), ("g8p non-hot", ~g8ph)):
    from collections import Counter
    c = Counter(cat(E[kk]) for kk, b in zip(key, m) if b); print(nm, {k: round(v / sum(c.values()), 3) for k, v in c.items()})
