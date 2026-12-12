exec(open("a2an.py", encoding="utf-8").read().split("hi = s8 >= .15")[0])
drop = np.nan_to_num(feat["drop"], nan=0.0)
pools["gdp"] = (np.array([kk in ld("ed_gdp.json") for kk in key]), 44.5)
g20 = np.array([kk in ld("ed_g20.json") for kk in key]); gx = np.array([kk in ld("ed_gxt.json") for kk in key])
print(f"{'pool':8s} {'n':>5s} {'prec':>5s} {'top%':>5s} | median drop amp core dbic sig s8")
for n, (m, p) in sorted(pools.items(), key=lambda x: x[1][1]):
    t = m & top
    if t.sum() < 15: continue
    f = lambda v: np.nanmedian(v[t])
    print(f"{n:8s} {m.sum():5d} {p:5.1f} {top[m].mean():5.2f} | {f(drop):5.1f} {f(feat['amp']):6.1f} {f(feat['core']):5.0f} {f(feat['dbic']):6.1f} {f(feat['sig']):4.1f} {f(s8):.3f} | cur-share {np.mean(cur[m]):.2f}")
for nm, m in (("g20 new", g20), ("g20&gxt", g20 & gx), ("g20 ~gxt", g20 & ~gx), ("next 15-20", top & ~cur & (drop >= 15) & (drop < 20) & ~gx), ("gxt drop<20", gx & (drop < 20))):
    t = m & top; f = lambda v: np.nanmedian(v[t])
    print(f"{nm:10s} {m.sum():5d}  ---  | {f(drop):5.1f} {f(feat['amp']):6.1f} {f(feat['core']):5.0f} {f(feat['dbic']):6.1f} {f(feat['sig']):4.1f} {f(s8):.3f}")
