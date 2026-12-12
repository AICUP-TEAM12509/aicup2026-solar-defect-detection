exec(open("wp59_loo.py", encoding="utf-8").read().split('hi = s8 >= .15')[0])
hi = s8 >= .15; allnames = list(names)
cand = dict(n_p95=V["n_p95"], n_pk=V["n_pk"], amp=feat["amp"], n_sh=V["n_sh"])
for drop_pools in ([], ["hwI", "hwE"], ["hwI", "hwE", "g2s", "x2"], ["a15"], ["gdp"]):
    names = [n for n in allnames if n not in drop_pools]; print("== excluding", drop_pools, "pools", len(names))
    loo([~top, top & hi, top & ~hi], "base")
    for f, v0 in cand.items():
        v = np.nan_to_num(np.asarray(v0, float), nan=np.nanmedian(v0)); q = np.percentile(v[top & gl], 50)
        loo([~top, top & hi & (v >= q), top & hi & (v < q), top & ~hi & (v >= q), top & ~hi & (v < q)], f"{f} median split")
# partial: n_p95 within modules of low shift only (not whole-warm): does low n_p95 share still track precision?
names = allnames; sh = np.nan_to_num(V["n_sh"], nan=0); v = np.nan_to_num(V["n_p95"], nan=99); q = np.percentile(v[top & gl], 50); qs = np.percentile(sh[top & gl], 50)
loo([~top, top & hi & (v >= q), top & hi & (v < q), top & ~hi & (v >= q) & (sh < qs), top & ~hi & (v < q) & (sh < qs), top & ~hi & (sh >= qs)], "n_p95 x (s8lo split by shift)")
