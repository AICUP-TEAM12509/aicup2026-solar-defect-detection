import json, numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, gw, a15, x1, x2, vb2, vh = L("gq"), L("gw"), L("a15"), L("x1"), L("x2"), L("vb2"), L("vh")
C = json.load(open("cres.json")); Ed = {(r["k"], r["i"]): r for r in json.load(open("edgefeat.json"))}
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
def cres(r): return r.get("barea", 0) >= 30 and r["bdv"] >= .75 and r["bext_short"] >= .1 and r["bext_long"] >= .3 and r["f250"] < .3
def P(f): return np.array([bool(f(r["k"], r["i"])) for r in C])
cr = np.array([cres(r) for r in C]); q = P(lambda k, i: H(gq, k, i)); a15h = P(lambda k, i: H(a15, k, i)); hw = P(lambda k, i: H(gw, k, i) and not H(a15, k, i))
sx = np.array([Ed[(r["k"], r["i"])]["sx"] if Ed[(r["k"], r["i"])]["sx"] is not None else np.nan for r in C])
d2 = json.load(open("D:/aicup-solar/runs/wp46/test-obj-det.json", encoding="utf-8")); a2 = np.array([d2[r["k"]][r["i"]] for r in C])
pools = {"x2 3.5": P(lambda k, i: H(x2, k, i) and not H(a15, k, i)), "hwI 17": hw & (sx < .75), "x1 21.5": P(lambda k, i: H(x1, k, i) and not H(a15, k, i)),
         "hwE 29": hw & (sx >= .75), "vhR 32": P(lambda k, i: H(vb2, k, i) and not H(vh, k, i)), "aband 33": a15h & (a2 >= .15) & (a2 < .25), "a15 42": a15h,
         "a15 top(a>=.5)": a15h & (a2 >= .5), "rest": ~q & ~P(lambda k, i: H(x1, k, i) or H(x2, k, i)) & ~hw}
print("crescent total", cr.sum(), "in gq hot", (cr & q).sum(), "not hot", (cr & ~q).sum(), "frames", len({C[j]["k"] for j in np.nonzero(cr & ~q)[0]}))
for p, m in pools.items(): print(f"{p:15s} n {m.sum():5d} crescent frac {np.mean(cr[m]):.3f}")
np.save("cres_mask.npy", cr)
