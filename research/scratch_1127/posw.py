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
Tq = {(r["k"], r["i"]): r for r in json.load(open("posc_test.json"))}
fin = lambda r: [o for o in r["oth"] if np.isfinite(o[2])]
key = [(r["k"], r["i"]) for r in ok]
gm = {tuple(x) for x in json.load(open("g8pm_pool.json"))} if isinstance(json.load(open("g8pm_pool.json")), list) else set()
def show(name, sel):
    sel = set(sel); m = np.array([kk in sel for kk in key])
    print(f"{name}: n {len(sel)} (in feat {int(m.sum())}) | " + " ".join(f"{p.split()[0]} {int((m & pm).sum())}" for p, pm in pools.items())
          + f" | g8pm {len(sel & gm)} | g8 hot {sum(H(g8, k, i) for k, i in sel)}")
for lo, th in ((1.5, 2.5), (1, 2), (2, 3)):
    A = [k for k, r in Tq.items() if not r["hot"] and r["z"] >= lo and len(fin(r)) >= 2 and min(o[2] for o in fin(r)) >= th]
    show(f"ADD own>={lo} all zat>={th}", A)
D = [k for k, r in Tq.items() if r["hot"] and len(fin(r)) >= 2 and max(o[2] for o in fin(r)) < 1]
show("DEL max zat<1", D)
hwset = {kk for kk, b in zip(key, hw) if b}
show("DEL minus hw", set(D) - hwset)
show("DEL minus hw minus a15", {kk for kk in set(D) - hwset if not H(a15, *kk)})
