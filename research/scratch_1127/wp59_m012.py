"""GPT round 13: PV-HSD val, sequence-grouped CV.  M0 = detector(old, agc) + drop + core + whole-warm (n_sh, f_sh-free);
M1 = M0 + n_p95 ; M2 = M0 + n_pk.  Logistic regression on top modules.  Report AP and, inside the deployed-like set A,
precision of the lowest-scored 10/25/40% (deletion pools)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import GroupKFold
Z = np.load("eval56.npz"); W = np.load("wp59_pv.npy"); y = Z["meta"][:, 2] == 1; seq = Z["seq"]
F = Z["feat__he"]; top = F[:, 0] == 1
nz = lambda a, d=0: np.nan_to_num(a.astype(float), nan=d)
old, agc, drop, core = Z["old__he"], Z["agc__he"], nz(F[:, 2], -10), nz(F[:, 1], 0)
n_pk, n_p95, n_sh = nz(W[:, 2], 0), nz(W[:, 3], 0), nz(W[:, 4], 0)
base = [old, agc, drop, core, n_sh]
X = {"M0": np.c_[tuple(base)], "M1": np.c_[tuple(base + [n_p95])], "M2": np.c_[tuple(base + [n_pk])], "M3": np.c_[tuple(base + [n_p95, n_pk])]}
A = top & ((old >= .15) | (drop >= 30)); idx = np.flatnonzero(top); g = seq[idx]
for rep in range(3):
    gk = GroupKFold(5); perm = np.random.default_rng(rep).permutation(np.unique(g)); gmap = {s: j for j, s in enumerate(perm)}; gg = np.array([gmap[s] for s in g])
    print(f"-- repeat {rep}")
    for name, Xm in X.items():
        p = np.zeros(len(idx))
        for tr, te in gk.split(idx, y[idx], gg):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xm[idx][tr], y[idx][tr]); p[te] = m.predict_proba(Xm[idx][te])[:, 1]
        P = np.full(len(y), np.nan); P[idx] = p
        out = []
        for nm, S in (("A&det", A & (old >= .15)), ("A&rule", A & (old < .15))):
            s = P[S]; yy = y[S]; o = np.argsort(s)
            out.append(f"{nm} n{S.sum()} prec {yy.mean():.2f} low10/25/40% " + "/".join(f"{yy[o[:max(1, int(f * len(o)))]].mean():.2f}" for f in (.1, .25, .4)))
        print(f"{name} AP(top) {AP(y[idx], p):.3f} | " + " | ".join(out))
