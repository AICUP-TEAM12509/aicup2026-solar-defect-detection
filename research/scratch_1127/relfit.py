"""NNLS over 10 LB-measured pools (incl. g8pw deletions = 0%): precision per rel bin. Which bins of rel>=.98 are weak?"""
import json, numpy as np
from pathlib import Path
from scipy.optimize import nnls
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, gw, a15, x1, x2, vb2, vh, g8p, g8, g8pw = (L(n) for n in ("gq", "gw", "a15", "x1", "x2", "vb2", "vh", "g8p", "g8", "g8pw"))
X = {(r["k"], r["i"]): r for r in json.load(open("topx.json"))}
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
F = json.load(open("feat2.json")); E = {(q["k"], q["i"]): q for q in json.load(open("edgefeat.json"))}
d2 = json.load(open("D:/aicup-solar/runs/wp46/test-obj-det.json", encoding="utf-8"))
m4c = json.load(open("D:/aicup-solar/runs/wp29c/mean-4.json", encoding="utf-8"))
ok = [q for q in F if "pk" in q]; key = [(q["k"], q["i"]) for q in ok]
P = lambda f: np.array([bool(f(k, i)) for k, i in key])
a2 = np.array([d2[k][i] for k, i in key])
m4 = np.array([m4c[k]["det"][i] if len(m4c[k]["det"]) == len(gq[k]) else np.nan for k, i in key])
a15h = P(lambda k, i: H(a15, k, i)); hw = P(lambda k, i: H(gw, k, i) and not H(a15, k, i))
sx = np.array([E[kk]["sx"] if E[kk]["sx"] is not None else np.nan for kk in key])
pools = {"x2": (P(lambda k, i: H(x2, k, i) and not H(a15, k, i)), 3.5), "gsR": (a15h & (m4 < .15) & (a2 >= .15), 10), "hwI": (hw & (sx < .75), 17),
         "x1": (P(lambda k, i: H(x1, k, i) and not H(a15, k, i)), 21.5), "hwE": (hw & (sx >= .75), 29), "vhR": (P(lambda k, i: H(vb2, k, i) and not H(vh, k, i)), 32),
         "aband": (a15h & (a2 >= .15) & (a2 < .25), 33), "a15": (a15h, 42), "prop": (P(lambda k, i: H(g8p, k, i) and not H(g8, k, i)), 24.7),
         "pwdel": (P(lambda k, i: H(g8p, k, i) and not H(g8pw, k, i)), 0.0)}
rel = np.array([X[kk]["rel"] for kk in key]); n250 = np.array([X[kk]["n250"] for kk in key]); mx = np.array([X[kk]["mx"] for kk in key])
area = np.array([X[kk]["area"] for kk in key])
inw = P(lambda k, i: H(g8pw, k, i))
names = list(pools)


def fit(bins, label):
    A = np.array([[np.mean(b[pools[n][0]]) for b in bins] for n in names]); y = np.array([pools[n][1] / 100 for n in names])
    w = np.sqrt([pools[n][0].sum() for n in names]); s, _ = nnls(A * w[:, None], y * w)
    res = A @ s - y
    print(f"{label}: p = {np.round(s, 3)} | rms resid {np.sqrt(np.average(res ** 2, weights=w ** 2)):.3f} | g8pw hot per bin {[int((b & inw).sum()) for b in bins]}")
    print("   resid by pool", dict(zip(names, np.round(res * 100, 1))))


lo = rel < .98
fit([lo, ~lo], "2 bins <.98 / >=.98")
fit([lo, (rel >= .98) & (rel < 1.0), rel >= 1.0], "3 bins <.98 / [.98,1) / >=1")
fit([lo, (rel >= .98) & (rel < .995), rel >= .995], "3 bins <.98 / [.98,.995) / >=.995")
fit([lo, ~lo & (n250 < 5), ~lo & (n250 >= 5)], "3 bins <.98 / top n250<5 / n250>=5")
fit([lo, ~lo & (m4 < .15), ~lo & (m4 >= .15) & (m4 < .4), ~lo & (m4 >= .4)], "4 bins <.98 / top det<.15 / .15-.4 / >=.4")
print("mx pct", np.percentile(mx, [50, 90, 99, 100]), "n250 among rel>=.98 pct", np.percentile(n250[~lo], [10, 25, 50, 75, 90]))
