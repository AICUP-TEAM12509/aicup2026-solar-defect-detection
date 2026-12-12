exec(open("wp59_nnls.py", encoding="utf-8").read().split('def fitb')[0])
def loo(bins, lab):
    A = np.array([[np.mean(b[pools[n][0]]) for b in bins] for n in names]); y = np.array([pools[n][1] / 100 for n in names])
    w = np.sqrt([pools[n][0].sum() for n in names]); err = []
    for j in range(len(names)):
        m = np.arange(len(names)) != j; s, _ = nnls(A[m] * w[m, None], y[m] * w[m]); err.append(A[j] @ s - y[j])
    s, _ = nnls(A * w[:, None], y * w); err = np.array(err)
    print(f"{lab:34s} LOO rms {np.sqrt(np.average(err ** 2, weights=w ** 2)):.3f} (unw {np.sqrt(np.mean(err ** 2)):.3f}) | full p {np.round(np.minimum(s, 9), 2)} | hot/bin {[int((b & gl).sum()) for b in bins]}")
hi = s8 >= .15
loo([~top, top & hi, top & ~hi], "base")
loo([~top, top & hi & (drop >= 30), top & hi & (drop < 30), top & ~hi & (drop >= 30), top & ~hi & (drop < 30)], "base+drop30")
fs2 = fs + ["f_sh"]; V["f_sh"] = np.array([W5[kk]["f_sh"] if kk in W5 else np.nan for kk in key], float)
for f in fs2:
    v = np.nan_to_num(V[f], nan=np.nanmedian(V[f]))
    for qq in ([50], [33.3, 66.7]):
        q = np.percentile(v[top & gl], qq); e = [-np.inf, *q, np.inf]
        B = [top & (v >= e[a]) & (v < e[a + 1]) for a in range(len(e) - 1)]
        loo([~top] + [b & hi for b in B] + [b & ~hi for b in B], f"{f} {len(B)} bins")
