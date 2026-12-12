import json, numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, gw, a15, x1, x2, vb2, vh = L("gq"), L("gw"), L("a15"), L("x1"), L("x2"), L("vb2"), L("vh")
F = json.load(open("feat2.json")); E = json.load(open("edgefeat.json"))
Ed = {(r["k"], r["i"]): r for r in E}
d2 = json.load(open("D:/aicup-solar/runs/wp46/test-obj-det.json", encoding="utf-8"))
m4c = json.load(open("D:/aicup-solar/runs/wp29c/mean-4.json", encoding="utf-8"))
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
ok = [r for r in F if "pk" in r]
def P(f): return np.array([bool(f(r["k"], r["i"])) for r in ok])
a2 = np.array([d2[r["k"]][r["i"]] for r in ok])
m4 = np.array([m4c[r["k"]]["det"][r["i"]] if len(m4c[r["k"]]["det"]) == len(gq[r["k"]]) else np.nan for r in ok])
a15h = P(lambda k, i: H(a15, k, i)); hw = P(lambda k, i: H(gw, k, i) and not H(a15, k, i)); q = P(lambda k, i: H(gq, k, i))
sx = np.array([Ed[(r["k"], r["i"])]["sx"] if Ed[(r["k"], r["i"])]["sx"] is not None else np.nan for r in ok])
pools = {"x2 3.5": P(lambda k, i: H(x2, k, i) and not H(a15, k, i)), "gsR 10": a15h & (m4 < .15) & (a2 >= .15), "hwI 17": hw & (sx < .75),
         "x1 21.5": P(lambda k, i: H(x1, k, i) and not H(a15, k, i)), "hwE 29": hw & (sx >= .75), "vhR 32": P(lambda k, i: H(vb2, k, i) and not H(vh, k, i)),
         "aband 33": a15h & (a2 >= .15) & (a2 < .25), "a15 42": a15h, "rest": ~q & ~P(lambda k, i: H(x1, k, i) or H(x2, k, i)) & ~hw}
prec = [3.5, 10, 17, 21.5, 29, 32, 33, 42]
names = [n for n in ok[0] if n not in ("k", "i")]
print("pool sizes", {p: int(m.sum()) for p, m in pools.items()})
res = []
for n in names:
    v = np.array([r.get(n, np.nan) for r in ok], float)
    means = [np.nanmedian(v[m]) for m in pools.values()]
    rho = np.corrcoef(np.argsort(np.argsort(means[:8])), np.argsort(np.argsort(prec)))[0, 1]
    res.append((rho, n, means))
for rho, n, means in sorted(res, key=lambda x: -x[0]):
    print(f"{n:7s} rho {rho:+.2f} |", " ".join(f"{m:7.2f}" for m in means))
print("cols:", list(pools))
SAT = json.load(open("sat.json"))
s255 = np.array([SAT[r["k"]]["m"][r["i"]][0] for r in ok]); s250 = np.array([SAT[r["k"]]["m"][r["i"]][1] for r in ok]); s240 = np.array([SAT[r["k"]]["m"][r["i"]][2] for r in ok])
for nm, v in [("n255", s255), ("n250", s250), ("n240", s240)]:
    print(nm, " ".join(f"{p}: frac>0 {np.mean(v[m] > 0):.2f} med {np.median(v[m]):.0f}" for p, m in pools.items()))
print("non-hot modules with n255>0:", int(((s255 > 0) & ~q).sum()), " >=5:", int(((s255 >= 5) & ~q).sum()), " n250>=10:", int(((s250 >= 10) & ~q).sum()))
print("gq hot with n255>0:", int(((s255 > 0) & q).sum()), "of", int(q.sum()))
