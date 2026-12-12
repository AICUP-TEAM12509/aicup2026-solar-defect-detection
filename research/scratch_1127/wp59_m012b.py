exec(open("wp59_m012.py", encoding="utf-8").read().split('base = [')[0])
base = [drop, core, n_sh]
X = {"N0 drop+core+sh": np.c_[tuple(base)], "N1 +n_p95": np.c_[tuple(base + [n_p95])], "N2 +n_pk": np.c_[tuple(base + [n_pk])], "N3 +both": np.c_[tuple(base + [n_p95, n_pk])]}
A = top & ((old >= .15) | (drop >= 30)); idx = np.flatnonzero(top); g = seq[idx]
for rep in range(2):
    gk = GroupKFold(5); perm = np.random.default_rng(rep).permutation(np.unique(g)); gmap = {s: j for j, s in enumerate(perm)}; gg = np.array([gmap[s] for s in g])
    print(f"-- repeat {rep}")
    for name, Xm in X.items():
        p = np.zeros(len(idx))
        for tr, te in gk.split(idx, y[idx], gg):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xm[idx][tr], y[idx][tr]); p[te] = m.predict_proba(Xm[idx][te])[:, 1]
        P = np.full(len(y), np.nan); P[idx] = p; out = []
        for nm, S in (("A&det", A & (old >= .15)), ("A&rule", A & (old < .15)), ("A all", A)):
            s = P[S]; yy = y[S]; o = np.argsort(s)
            out.append(f"{nm} low10/25/40% " + "/".join(f"{yy[o[:max(1, int(f * len(o)))]].mean():.2f}" for f in (.1, .25, .4)) + f" high25% {yy[o[-int(.25 * len(o)):]].mean():.2f}")
        print(f"{name:16s} AP(top) {AP(y[idx], p):.3f} | " + " | ".join(out))
