import json, numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
g8, gq, gw, a15 = L("g8"), L("gq"), L("gw"), L("a15")
pal = set(json.load(open("palz.json", encoding="utf-8")))
m4 = json.load(open("D:/aicup-solar/runs/wp29c/mean-4.json", encoding="utf-8"))
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e800 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
hwset = {(k, i) for k in pal for i in range(len(gw[k])) if H(gw, k, i) and not H(a15, k, i)}
rows = []
for k in g8:
    if "/IR/" not in k: continue
    for i, o in enumerate(g8[k]):
        if o["label"] != "hotspot": continue
        if k not in pal: g = "grey (TEXT guard) 15%"
        elif (k, i) in hwset: g = "hw edge 29%"
        else:
            s = e800.get((k, i)); d4 = m4[k]["det"][i] if len(m4[k]["det"]) == len(g8[k]) else None
            if s is None: g = "colour, no ens score"
            elif d4 is not None and d4 < .15 and not H(gq, k, i): g = "swap-in (800) "
            elif s >= .5: g = "det800 >=.5"
            elif s >= .25: g = "det800 .25-.5"
            elif s >= .15: g = "det800 .15-.25"
            else: g = "det800 <.15 (zonly etc)"
        rows.append(g)
import collections
c = collections.Counter(rows); P = len(rows); print("g8 hotspot P", P)
for g, n in sorted(c.items()): print(f"{g:28s} {n:5d} {n / P:.1%}")
G = 1337; Sg = .43863 * (P + G) / 2; print("S est", round(Sg, 1), "precision", round(Sg / P, 3))
for q in (0, .05, .10, .15):
    D = (2 * Sg - .499 * (P + G)) / (2 * q - .499); print(f"delete-only to .499 with q={q}: D={D:.0f} ({D / P:.0%})")
print("perfect deletion upper bound", round(2 * Sg / (Sg + G), 3))
