"""Learning from label proportions: module-level p(hot) on colour IR from 11 LB-measured bags.
Hard gate p=0 when rel<.98 (g8pw: 215 such deletions had ~0 precision). Logistic on a few features otherwise."""
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
from scipy.optimize import minimize
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.array([e8.get(kk, np.nan) for kk in key]); F2 = {(q["k"], q["i"]): q for q in F}
pkz = np.array([F2[kk]["pk_z"] for kk in key]); medz = np.array([F2[kk]["med_z"] for kk in key])
MF = {(q["k"], q["i"]): q for q in json.load(open("mf.json"))}; zc9 = np.array([MF[kk]["zc9"] for kk in key])
top = rel >= .98; edge = np.nan_to_num(sx, nan=0) >= .75
lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
d = np.where(np.isnan(s8), np.nan_to_num(m4, nan=0), s8)
sat = (n250 / np.maximum(area, 1))
Xf = np.column_stack([np.ones(len(key)), lg(d), edge, np.clip(medz, -3, 6), np.clip(pkz, -3, 15), np.log1p(n250)])
fn = ["b0", "logit det", "edge", "med_z", "pk_z", "log n250"]
pools["g8pw colour"] = (inw.copy(), 48.8); pools["nonhot top"] = (top & ~inw, 10.5)
nm = list(pools)
def bagp(b, sel, cols):
    p = np.where(top, 1 / (1 + np.exp(-(Xf[:, cols] @ b))), 0); return np.array([p[pools[n][0]].mean() for n in sel]), p
def fitc(sel, cols, lam=.05):
    y = np.array([pools[n][1] / 100 for n in sel]); w = np.array([np.sqrt(pools[n][0].sum()) for n in sel])
    f = lambda b: np.sum((w * (bagp(b, sel, cols)[0] - y)) ** 2) / np.sum(w ** 2) + lam * np.sum(b[1:] ** 2) / 100
    r = minimize(f, np.zeros(len(cols)), method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-5, fatol=1e-10)); return r.x
for cols in ([0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]):
    b = fitc(nm, cols); bp, p = bagp(b, nm, cols)
    loo = []
    for x in nm:
        bb = fitc([m for m in nm if m != x], cols); loo.append(bagp(bb, [x], cols)[0][0])
    y = np.array([pools[n][1] / 100 for n in nm])
    print("feat", [fn[c] for c in cols], "coef", np.round(b, 2))
    print("   fit ", dict(zip(nm, np.round(bp * 100, 1))))
    print("   LOO ", dict(zip(nm, np.round(np.array(loo) * 100, 1))), "| LOO rms", round(float(np.sqrt(np.mean((np.array(loo) - y) ** 2)) * 100), 1))
    cand = top & ~inw
    q = p[cand]; o = np.sort(q)[::-1]
    print(f"   non-hot top {cand.sum()}: sum p {q.sum():.0f}; p>.35 {int((q > .35).sum())} p>.30 {int((q > .30).sum())} p>.25 {int((q > .25).sum())} | g8pw hot p<.2 {int((p[inw] < .2).sum())} sum p hot {p[inw].sum():.0f}")
pass; json.dump(key, open("llp_key.json", "w"))
cols = [0, 1, 2, 3, 5]; b = fitc(nm, cols); bp, p = bagp(b, nm, cols)
cand = top & ~inw; order = np.argsort(-np.where(cand, p, -1))
x1m = pools["x1"][0]; x2m = pools["x2"][0]; hwm = pools["hwI"][0] | pools["hwE"][0]; gsm = pools["gsR"][0]
for n in (100, 200, 300, 500):
    s = order[:n]; print(f"top {n} non-hot: mean p {p[s].mean():.3f} | x1 {int(x1m[s].sum())} x2 {int(x2m[s].sum())} hw {int(hwm[s].sum())} gsR {int(gsm[s].sum())} other {int((~(x1m|x2m|hwm|gsm))[s].sum())} | med det {np.median(d[s]):.3f} edge {edge[s].mean():.2f}")
