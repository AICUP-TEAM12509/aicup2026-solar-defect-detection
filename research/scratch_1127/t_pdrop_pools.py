exec(open("a2pool2.py", encoding="utf-8").read().split('print(f"{\'pool\'')[0])
from scipy.stats import spearmanr
P = {(o["k"], o["i"]): o for o in json.load(open("a2pdrop.json"))}
gp = lambda f: np.array([P[kk][f] if kk in P and P[kk].get(f) is not None else np.nan for kk in key], float)
pdrop, ppos = gp("pdrop"), gp("ppos")
core = np.nan_to_num(feat["core"], nan=999.)
rows = []
for n, (m, p) in sorted(pools.items(), key=lambda x: x[1][1]):
    t = m & top
    if t.sum() < 15: continue
    pr = p / top[m].mean()
    rows.append((n, pr, np.nanmedian(drop[t]), np.nanmedian(pdrop[t]), np.nanmean(ppos[t]), np.mean(drop[t] >= 30), np.mean(pdrop[t] >= 30), np.mean(core[t] <= 30)))
    print(f"{n:8s} n {t.sum():4d} prec/top {pr:5.1f} | drop {rows[-1][2]:5.1f} pdrop {rows[-1][3]:5.1f} ppos {rows[-1][4]:.2f} | drop>=30 {rows[-1][5]:.2f} pdrop>=30 {rows[-1][6]:.2f} core<=30 {rows[-1][7]:.2f}")
A = np.array([r[1:] for r in rows])
for j, nm in enumerate(("med drop", "med pdrop", "mean ppos", "drop>=30", "pdrop>=30", "core<=30")):
    print(f"Spearman prec vs {nm:10s} {spearmanr(A[:, 0], A[:, j + 1])[0]:+.2f}")
g2s = np.array([kk in ld("ed_g2s.json") for kk in key]); rem = g20 & ~g2s
for nm, m in (("g2s", g2s), ("g20 rest(core>30)", rem), ("gdp", pools["gdp"][0])):
    t = m & top; print(f"{nm:18s} n {t.sum():4d} drop {np.nanmedian(drop[t]):5.1f} pdrop {np.nanmedian(pdrop[t]):5.1f} ppos {np.nanmean(ppos[t]):.2f} pdrop>=30 {np.mean(pdrop[t] >= 30):.2f}")
