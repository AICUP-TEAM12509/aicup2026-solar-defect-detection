"""After g8pw (rel<.98 deletions had ~0 precision): where is the next gain?
1) rel distribution of g8pw colour hotspots; 2) grey-frame hotspot count; 3) LB pools restricted to rel>=.98 with
conditional precision = pool precision / fraction(rel>=.98), assuming rel<.98 members are ~0."""
import json, numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, gw, a15, x1, x2, vb2, vh, g8p, g8, g8pw, g8pm = (L(n) for n in ("gq", "gw", "a15", "x1", "x2", "vb2", "vh", "g8p", "g8", "g8pw", "g8pm"))
X = {(r["k"], r["i"]): r for r in json.load(open("topx.json"))}
pal = set(json.load(open("palz.json")))
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
nh = lambda d, ks: sum(o["label"] == "hotspot" for k in ks for o in d[k])
grey = [k for k in g8pw if k not in pal]
print("frames colour", len(pal), "grey", len(grey), "| g8pw hot colour", nh(g8pw, pal), "grey", nh(g8pw, grey), "| g8p hot colour", nh(g8p, pal), "grey", nh(g8p, grey))
print("topx rows", len(X), "frames", len({k for k, _ in X}))
rel = lambda kk: X[kk]["rel"] if kk in X else np.nan
hot = [kk for kk in X if H(g8pw, *kk)]
r = np.array([rel(kk) for kk in hot])
print("g8pw colour hot rel bins:", {f"[{a},{b})": int(((r >= a) & (r < b)).sum()) for a, b in ((0, .98), (.98, .99), (.99, .995), (.995, 1.0), (1.0, 1.01), (1.01, 9))})
allr = np.array([X[kk]["rel"] for kk in X])
print("all colour modules rel bins:", {f"[{a},{b})": int(((allr >= a) & (allr < b)).sum()) for a, b in ((0, .98), (.98, .99), (.99, .995), (.995, 1.0), (1.0, 1.01), (1.01, 9))})
non = [kk for kk in X if not H(g8pw, *kk)]
rn = np.array([rel(kk) for kk in non])
print("g8pw colour NON-hot rel>=.98:", int((rn >= .98).sum()), ">=.99", int((rn >= .99).sum()), ">=1.0", int((rn >= 1.0).sum()))
# pools (module sets) on colour frames
F = json.load(open("feat2.json")); E = {(q["k"], q["i"]): q for q in json.load(open("edgefeat.json"))}
d2 = json.load(open("D:/aicup-solar/runs/wp46/test-obj-det.json", encoding="utf-8"))
m4c = json.load(open("D:/aicup-solar/runs/wp29c/mean-4.json", encoding="utf-8"))
ok = [q for q in F if "pk" in q]
key = [(q["k"], q["i"]) for q in ok]
P = lambda f: np.array([bool(f(k, i)) for k, i in key])
a2 = np.array([d2[k][i] for k, i in key])
m4 = np.array([m4c[k]["det"][i] if len(m4c[k]["det"]) == len(gq[k]) else np.nan for k, i in key])
a15h = P(lambda k, i: H(a15, k, i)); hw = P(lambda k, i: H(gw, k, i) and not H(a15, k, i))
sx = np.array([E[kk]["sx"] if E[kk]["sx"] is not None else np.nan for kk in key])
pools = {"x2 3.5": P(lambda k, i: H(x2, k, i) and not H(a15, k, i)), "gsR 10": a15h & (m4 < .15) & (a2 >= .15), "hwI 17": hw & (sx < .75),
         "x1 21.5": P(lambda k, i: H(x1, k, i) and not H(a15, k, i)), "hwE 29": hw & (sx >= .75), "vhR 32": P(lambda k, i: H(vb2, k, i) and not H(vh, k, i)),
         "aband 33": a15h & (a2 >= .15) & (a2 < .25), "a15 42": a15h, "prop 24.7": P(lambda k, i: H(g8p, k, i) and not H(g8, k, i))}
R = np.array([rel(kk) for kk in key]); top = R >= .98
inw = P(lambda k, i: H(g8pw, k, i))
print(f"{'pool':10s} {'n':>5s} {'f>=.98':>6s} {'cond%':>6s} | n>=.98 now-hot not-hot")
for n, m in pools.items():
    p = float(n.split()[1]); f = top[m].mean()
    print(f"{n:10s} {m.sum():5d} {f:6.2f} {p / f:6.1f} | {int((m & top).sum()):5d} {int((m & top & inw).sum()):5d} {int((m & top & ~inw).sum()):5d}")
pm = P(lambda k, i: H(g8pm, k, i) and not H(g8p, k, i))
print("g8pm adds", int(pm.sum()), "rel>=.98", int((pm & top).sum()))
# overlap of candidate add pools (rel>=.98, not hot now)
cand = {n: pools[n] & top & ~inw for n in ("x2 3.5", "gsR 10", "hwI 17", "x1 21.5")}
cand["g8pm"] = pm & top & ~inw
u = np.zeros(len(key), bool)
for n, m in cand.items(): print("cand", n, int(m.sum()), "new vs union so far", int((m & ~u).sum())); u |= m
print("union adds", int(u.sum()))
json.dump({"key": key, "rel": R.tolist()}, open("pwnext_keys.json", "w"))
