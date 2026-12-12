exec(open("wp59_loo.py", encoding="utf-8").read().split('hi = s8 >= .15')[0])
v = np.nan_to_num(V["n_p95"], nan=-9); pk = np.nan_to_num(V["n_pk"], nan=-9); lo8 = s8 < .15
qs = np.percentile(v[top & gl], [33.3, 50, 66.7, 90]); print("gdl-hot top n_p95 q33/50/67/90", qs.round(2))
print("pool   n(top)  LBprec | share n_p95>=q67  >=q90 | mean n_p95 | share s8lo")
for n in sorted(names, key=lambda n: pools[n][1]):
    m = pools[n][0] & top
    print(f"{n:6s} {m.sum():5d}  {pools[n][1]:5.1f} | {np.mean(v[m] >= qs[2]):.2f} {np.mean(v[m] >= qs[3]):.2f} | {np.mean(v[m]):.2f} | {np.mean(lo8[m]):.2f}")
C = top & ~gl & lo8
for q in qs[2:]:
    m = C & (v >= q); print(f"add pool top&~hot&s8<.15&n_p95>={q:.2f}: n {m.sum()} | overlap with measured pools", {n: int((m & pools[n][0]).sum()) for n in names if (m & pools[n][0]).sum()})
