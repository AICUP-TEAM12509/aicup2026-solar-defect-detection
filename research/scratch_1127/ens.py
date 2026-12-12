import json, numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, gw, a15, x1, x2, vb2, vh = L("gq"), L("gw"), L("a15"), L("x1"), L("x2"), L("vb2"), L("vh")
D = json.load(open("det_multi.json"))
keys = sorted(json.load(open("palz.json", encoding="utf-8")))
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
idx = [(k, i) for k in keys for i in range(len(gq[k]))]
col = {t: np.array([D[t][k][i] for k, i in idx]) for t in D}
m4 = np.mean([col[f"{n}@640"] for n in ["y11s", "y11s_m", "y26m", "y26m_m"]], 0)
E = {"m4@640": m4,
     "m4@all4": np.mean([col[f"{n}@{s}"] for n in ["y11s", "y11s_m", "y26m", "y26m_m"] for s in ["640", "640a", "800", "960"]], 0),
     "m6@640": np.mean([col[f"{n}@640"] for n in ["y11s", "y11s_m", "y26m", "y26m_m", "y11m", "y11m_m"]], 0),
     "m6@all4": np.mean([col[t] for t in col], 0),
     "m6@640+640a": np.mean([col[f"{n}@{s}"] for n in ["y11s", "y11s_m", "y26m", "y26m_m", "y11m", "y11m_m"] for s in ["640", "640a"]], 0),
     "m6@800": np.mean([col[f"{n}@800"] for n in ["y11s", "y11s_m", "y26m", "y26m_m", "y11m", "y11m_m"]], 0)}
d2 = json.load(open("D:/aicup-solar/runs/wp46/test-obj-det.json", encoding="utf-8")); a2 = np.array([d2[k][i] for k, i in idx])
q = np.array([H(gq, k, i) for k, i in idx]); a15h = np.array([H(a15, k, i) for k, i in idx])
hwall = np.array([H(gw, k, i) and not H(a15, k, i) for k, i in idx]); hwk = hwall & q
zonly = q & ~hwk & (m4 < .15) & (a2 < .15)
C = q & ~hwk & ~zonly
print("current det-based C", C.sum(), "hwkeep", hwk.sum(), "zonly", zonly.sum())
pools = {"x1 21.5%": np.array([H(x1, k, i) and not H(a15, k, i) for k, i in idx]), "x2 3.5%": np.array([H(x2, k, i) and not H(a15, k, i) for k, i in idx]),
         "gsR ~10%": a15h & ~np.array([H(gq, k, i) or H(gw, k, i) and False for k, i in idx]) & (m4 < .15) & ~zonly,
         "aband 33%": a15h & (a2 >= .15) & (a2 < .25), "vhR 32%": np.array([H(vb2, k, i) and not H(vh, k, i) for k, i in idx])}
for name, e in E.items():
    t = np.sort(e[~hwk & ~zonly])[::-1][C.sum() - 1]
    new = (e >= t) & ~hwk & ~zonly
    print(f"{name:12s} thr {t:.3f} off {int((C & ~new).sum()):4d} on {int((new & ~C).sum()):4d} |", " ".join(f"{p}:{e[m].mean():.3f}" for p, m in pools.items()))
json.dump({"idx": idx}, open("ens_idx.json", "w"))
np.savez("ens.npz", **{k.replace("@", "_").replace("+", "p"): v for k, v in E.items()}, C=C, hwk=hwk, zonly=zonly, q=q)
