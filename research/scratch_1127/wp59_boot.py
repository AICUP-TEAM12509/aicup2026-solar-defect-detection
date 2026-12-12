exec(open("wp59_nnls.py", encoding="utf-8").read().split('def fitb')[0])
hi = s8 >= .15; v = np.nan_to_num(V["n_p95"], nan=np.nanmedian(V["n_p95"]))
y = np.array([pools[n][1] / 100 for n in names]); w = np.sqrt([pools[n][0].sum() for n in names])
def design(q):
    lo = v < q; return [~top, top & hi & ~lo, top & hi & lo, top & ~hi & ~lo, top & ~hi & lo]
for qq in (25, 33.3, 50):
    q = np.percentile(v[top & gl], qq); B = design(q); A = np.array([[np.mean(b[pools[n][0]]) for b in B] for n in names])
    rng = np.random.default_rng(0); S = []
    for _ in range(2000):
        j = rng.integers(0, len(names), len(names)); s, _ = nnls(A[j] * w[j, None], y[j] * w[j]); S.append(s)
    S = np.array(S); s, _ = nnls(A * w[:, None], y * w)
    print(f"q{qq:4.1f}={q:.2f} full p {np.round(s, 2)} | boot median {np.round(np.median(S, 0), 2)} | 80% CI low bins: hi-lo [{np.percentile(S[:, 2], 10):.2f},{np.percentile(S[:, 2], 90):.2f}] lo-lo [{np.percentile(S[:, 4], 10):.2f},{np.percentile(S[:, 4], 90):.2f}] | P(hi-lo<.25) {np.mean(S[:, 2] < .25):.2f} | n del hi-lo {int((B[2] & gl).sum())} lo-lo {int((B[4] & gl).sum())}")
# per-pool view: share of pool's top members in low half vs cond precision
q = np.percentile(v[top & gl], 50)
for n in sorted(names, key=lambda n: pools[n][1] / top[pools[n][0]].mean()):
    m = pools[n][0] & top; print(f"  {n:6s} n {m.sum():5d} cond prec {pools[n][1] / top[pools[n][0]].mean():5.1f} | low-half share {np.mean(v[m] < q):.2f} | s8hi share {np.mean(hi[m]):.2f}")
