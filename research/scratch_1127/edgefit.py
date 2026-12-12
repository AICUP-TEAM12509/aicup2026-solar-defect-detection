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
key = [(r["k"], r["i"]) for r in ok]
cat = lambda e: None if e["sx"] is None else ("corner" if e["sx"] >= .75 and e["ly"] >= .75 else "long" if e["sx"] >= .75 else "short" if e["ly"] >= .75 else "inner")
C = ["inner", "long", "short", "corner"]
A = []; y = []; w = []
for (n, m), p in zip(pools.items(), prec):
    cs = [cat(E[kk]) for kk, b in zip(key, m) if b and cat(E[kk])]
    A.append([np.mean([c == x for c in cs]) for x in C]); y.append(p / 100); w.append(np.sqrt(len(cs)))
A, y, w = np.array(A), np.array(y), np.array(w)
sol, res = nnls(A * w[:, None], y * w); print("per-position precision (nnls, pools):", dict(zip(C, np.round(sol, 3))))
print("fitted vs measured:", np.round(A @ sol, 3), y)
# which pools/scores make up g8p hot short-end
sh = np.array([cat(E[kk]) == "short" for kk in key]) & g8ph
print("g8p hot short-end", int(sh.sum()), "| in a15", int((sh & a15h).sum()), "hwE", int((sh & pools["hwE 29"]).sum()), "vhR", int((sh & pools["vhR 32"]).sum()), "x1", int((sh & pools["x1 21.5"]).sum()))
print("  mean4 det quartiles", np.nanpercentile(m4[sh], [25, 50, 75]).round(3), "| all g8p hot", np.nanpercentile(m4[g8ph], [25, 50, 75]).round(3))
ct = np.array([E[kk]["ct"] if E[kk]["ct"] is not None else np.nan for kk in key])
print("  contrast quartiles", np.nanpercentile(ct[sh], [25, 50, 75]).round(1), "| all g8p hot", np.nanpercentile(ct[g8ph], [25, 50, 75]).round(1))
