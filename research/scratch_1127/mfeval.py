import json, numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, gw, a15, x1, x2, vb2, vh, g8p, g8 = L("gq"), L("gw"), L("a15"), L("x1"), L("x2"), L("vb2"), L("vh"), L("g8p"), L("g8")
for k in json.load(open("palz.json")):
    assert len(gq[k]) == len(g8p[k]) and all(a["points"] == b["points"] for a, b in zip(gq[k], g8p[k])), k
M = {(r["k"], r["i"]): r for r in json.load(open("mf.json"))}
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
Z = {n: np.array([M[(r["k"], r["i"])][n] for r in ok]) for n in ("zpk", "zc4", "zc6", "zc9")}
rank = lambda a: np.argsort(np.argsort(a))
print("pool sizes", {p: int(m.sum()) for p, m in pools.items()}, "g8p hot colour", int(g8ph.sum()))
for n, v in Z.items():
    med = np.array([np.median(v[m]) for m in pools.values()]); fr = np.array([(v[m] >= 4).mean() for m in pools.values()])
    print(f"{n} rho_med {np.corrcoef(rank(med), rank(prec))[0,1]:+.2f} rho_frac4 {np.corrcoef(rank(fr), rank(prec))[0,1]:+.2f} | med", " ".join(f"{x:6.2f}" for x in med), "| frac>=4", " ".join(f"{x:.2f}" for x in fr))
# new-signal pool: not hot in g8p, cell-scale strong, peak weak
np.save("mf_ok_keys.npy", np.array([f"{r['k']}|{r['i']}" for r in ok]))
for c in ("zc6", "zc9", "zc4"):
    for th in (4, 5, 6, 8):
        for pk in (3, 4, 6):
            m = ~g8ph & (Z[c] >= th) & (Z["zpk"] < pk)
            print(c, th, "pk<", pk, int(m.sum()), "| also in x1/x2 (tested adds):", int((m & (pools["x1 21.5"] | pools["x2 3.5"])).sum()), "hwI:", int((m & pools["hwI 17"]).sum()))
