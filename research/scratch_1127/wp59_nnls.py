exec(open("wp59_pools.py", encoding="utf-8").read().split('fs = [')[0])
fs = ["n_pk", "n_p95", "f_pk", "n_sh"]
V = {f: np.array([W5[kk][f] if kk in W5 else np.nan for kk in key], float) for f in fs}
gl = np.array([H(gdl, k, i) for k, i in key]); names = [n for n in pools if pools[n][0].sum() >= 20]
print("gdl colour hot", gl.sum(), "top share", top[gl].mean().round(3))
def fitb(bins, lab):
    A = np.array([[np.mean(b[pools[n][0]]) for b in bins] for n in names]); y = np.array([pools[n][1] / 100 for n in names])
    w = np.sqrt([pools[n][0].sum() for n in names]); s, _ = nnls(A * w[:, None], y * w); r = A @ s - y
    print(f"{lab}: p {np.round(s, 2)} rms {np.sqrt(np.average(r ** 2, weights=w ** 2)):.3f} | gdl-hot per bin {[int((b & gl).sum()) for b in bins]}")
hi = s8 >= .15
fitb([~top, top & hi, top & ~hi], "base  ~top / top&s8hi / top&s8lo")
for f in fs:
    v = np.nan_to_num(V[f], nan=np.nanmedian(V[f])); q = np.percentile(v[top & gl], [33.3, 66.7])
    T3 = [top & (v < q[0]), top & (v >= q[0]) & (v < q[1]), top & (v >= q[1])]
    fitb([~top] + [b & hi for b in T3] + [b & ~hi for b in T3], f"{f:6s} q{np.round(q, 2)} ~top | hi t1 t2 t3 | lo t1 t2 t3")
