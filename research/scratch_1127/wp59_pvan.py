import numpy as np
from sklearn.metrics import average_precision_score as AP
Z = np.load("eval56.npz"); W = np.load("wp59_pv.npy"); y = Z["meta"][:, 2] == 1
F = Z["feat__he"]; top = F[:, 0] == 1; drop = np.nan_to_num(F[:, 2], nan=-99); old = Z["old__he"]; agc = Z["agc__he"]
c = dict(n_pk=W[:, 2], n_p95=W[:, 3], n_sh=W[:, 4], f_pk=W[:, 5], f_p95=W[:, 6])
print("modules", len(y), "pos", y.sum(), "top", top.sum(), "pos in top", (y & top).sum())
for f, v in c.items():
    v = np.nan_to_num(v, nan=-9)
    print(f"{f:6s} AP all {AP(y, v):.3f} | top {AP(y[top], v[top]):.3f} (base {y[top].mean():.3f})")
# conditional: within the deployed-like set (top & (old>=.15 | drop>=30)), split by n_p95 at the TEST quantiles 1.05 / 1.20 / 1.52
A = top & ((old >= .15) | (drop >= 30)); v = np.nan_to_num(c["n_p95"], nan=-9)
print("deployed-like A", A.sum(), "prec", y[A].mean().round(3))
for q in (1.05, 1.20, 1.52):
    for nm, m in (("A&old>=.15", A & (old >= .15)), ("A&old<.15", A & (old < .15))):
        lo = m & (v < q); hi = m & (v >= q)
        print(f"  q {q:.2f} {nm:11s} low n {lo.sum():4d} prec {y[lo].mean() if lo.sum() else 0:.2f} | high n {hi.sum():4d} prec {y[hi].mean() if hi.sum() else 0:.2f}")
print("n_p95 quantiles among A (PV) ", np.percentile(v[A], [25, 33, 50]).round(2))
