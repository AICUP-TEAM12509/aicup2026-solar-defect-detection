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
X = {(r["k"], r["i"]): r for r in json.load(open("topx.json"))}
key = [(r["k"], r["i"]) for r in ok]
fs = {"mx": lambda r: r["mx"], "rel": lambda r: r["rel"], "has250": lambda r: r["n250"] > 0, "n250": lambda r: r["n250"], "has240": lambda r: r["n240"] > 0, "frac240": lambda r: r["n240"] / max(r["area"], 1)}
out = {n: [] for n in fs}
for n, m in pools.items():
    R = [X[kk] for kk, b in zip(key, m) if b]
    for f, fn in fs.items(): out[f].append(np.median([fn(r) for r in R]) if f in ("mx", "rel", "n250", "frac240") else np.mean([fn(r) for r in R]))
print("pools", list(pools))
for k, v in out.items():
    print(f"{k:8s} rho {np.corrcoef(rank(v), rank(prec))[0,1]:+.2f} |", " ".join(f"{x:7.3f}" for x in v))
allc = list(X.values()); hot = [X[kk] for kk, b in zip(key, g8ph) if b]; non = [X[kk] for kk, b in zip(key, g8ph) if not b]
for nm, R in (("g8p hot", hot), ("non-hot", non)):
    print(nm, len(R), "has250", round(np.mean([r["n250"] > 0 for r in R]), 3), "has240", round(np.mean([r["n240"] > 0 for r in R]), 3), "med rel", round(np.median([r["rel"] for r in R]), 3))
