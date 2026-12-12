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
from scipy.optimize import nnls
X = {(r["k"], r["i"]): r for r in json.load(open("topx.json"))}
key = [(r["k"], r["i"]) for r in ok]
h250 = np.array([X[kk]["n250"] > 0 for kk in key]); h245 = np.array([X[kk]["mx"] >= 245 for kk in key])
names = list(pools)
for thname, h in (("has250", h250), ("mx>=245", h245)):
    for sel in (["x2 3.5", "gsR 10", "x1 21.5", "vhR 32", "aband 33", "a15 42"], names):
        A = np.array([[np.mean(h[pools[n]]), 1 - np.mean(h[pools[n]])] for n in sel]); y = np.array([prec[names.index(n)] / 100 for n in sel])
        w = np.sqrt([pools[n].sum() for n in sel]); s, _ = nnls(A * w[:, None], y * w)
        print(f"{thname} {len(sel)} pools: p(with) {s[0]:.3f} p(without) {s[1]:.3f} | fitted {np.round(A @ s, 3)} vs {y}")
nh = g8ph & ~h250
print("g8p hot without >=250 px:", int(nh.sum()), "| a15", int((nh & a15h).sum()), "hwE", int((nh & pools['hwE 29']).sum()), "vhR", int((nh & pools['vhR 32']).sum()), "x1", int((nh & pools['x1 21.5']).sum()))
print("  det mean4 quartiles", np.nanpercentile(m4[nh], [25, 50, 75]).round(3), "vs hot with", np.nanpercentile(m4[g8ph & h250], [25, 50, 75]).round(3))
# within a15 core: has250 fraction by det band (does has250 just track det?)
for lo, hi in ((0, .15), (.15, .25), (.25, .4), (.4, .6), (.6, 1.1)):
    m = a15h & (m4 >= lo) & (m4 < hi); print(f"  a15 det [{lo},{hi}) n {m.sum():4d} has250 {h250[m].mean():.2f}")
