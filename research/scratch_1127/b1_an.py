import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
R = np.load("b1_rows.npy"); c, sh, sc, tp, ab, area, con = R.T
rel = (c - sh) / c; arear = area / ab; keep = sh / c
print("corr(rel drop, area ratio)", np.corrcoef(rel, arear)[0, 1].round(3), "corr(rel, contrast)", np.corrcoef(rel, con)[0, 1].round(3), "corr(rel, log box)", np.corrcoef(rel, np.log(ab))[0, 1].round(3))
X0 = np.stack([np.log(c), np.log(c / (1 - c + 1e-6)), con, arear, np.log(ab), np.log(area)], 1); X1 = np.column_stack([X0, keep, np.log(sh + 1e-3)])
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for nm, X in (("s0 only", X0[:, :2]), ("s0+contrast+area+size", X0), ("+ keep ratio", X1)):
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.), (X - X.mean(0)) / X.std(0), tp, cv=cv, method="predict_proba")[:, 1]
    print(f"{nm:24s} CV AUC {roc_auc_score(tp, p):.4f}", " | in s0 .1-.35:", round(roc_auc_score(tp[(c < .35)], p[c < .35]), 4))
print("precision by s0 bin x vanish (sh/s0 < .05):")
for lo, hi in ((.1, .2), (.2, .35), (.35, .5), (.5, 1.01)):
    s = (c >= lo) & (c < hi); v = keep < .05
    print(f"  s0 {lo}-{hi}: vanish n {int((s & v).sum()):4d} prec {tp[s & v].mean():.3f} | stays n {int((s & ~v).sum()):4d} prec {tp[s & ~v].mean():.3f}")
for t in (.02, .05, .1, .2, .3):
    v = keep < t; print(f"keep<{t}: share {v.mean():.3f} prec {tp[v].mean():.3f} vs rest {tp[~v].mean():.3f}")
