exec(open("a2an.py", encoding="utf-8").read().split("hi = s8 >= .15")[0])
rk = lambda a: np.argsort(np.argsort(a))
drop = np.nan_to_num(feat["drop"], nan=0.0); amp = np.nan_to_num(feat["amp"], nan=0.0)
cand = top & ~cur
print("top&~cur", cand.sum(), "| s8 pct among them", np.percentile(s8[cand], [50, 75, 90, 95]).round(3))
# add-side pools only (members not in a15 detector set): precision vs drop / amp, conditional on rel>=.98
for fn, v in [("drop", drop), ("amp", amp)]:
    rows = []
    for n, (m, p) in pools.items():
        t = m & top
        if t.sum() < 20 or n in ("a15", "gin"): continue
        rows.append((n, p / top[m].mean(), np.median(v[t]), np.median(s8[t])))
    pr = np.array([r[1] for r in rows])
    print(fn, "add-side pools: spearman(prec, median feat)", round(float(np.corrcoef(rk(pr), rk(np.array([r[2] for r in rows])))[0, 1]), 2),
          "| spearman(prec, median s8)", round(float(np.corrcoef(rk(pr), rk(np.array([r[3] for r in rows])))[0, 1]), 2))
    print("   ", " ".join(f"{r[0]}:{r[1]*100:.0f}%/{r[2]:.0f}/s8 {r[3]:.2f}" for r in sorted(rows, key=lambda r: r[1])))
gxt = ld("ed_gxt.json"); gx = np.array([kk in gxt for kk in key])
print("gxt adds", gx.sum(), "| drop pct", np.percentile(drop[gx], [25, 50, 75]).round(1), "| s8 pct", np.percentile(s8[gx], [25, 50, 75]).round(3))
for th in [30, 45, 57.6, 75]:
    c = cand & (drop >= th)
    print(f"cand drop>={th}: {c.sum()} | of which s8<.05 {(c & (s8 < .05)).sum()} | overlap gxt {(c & gx).sum()} | frames {len(set(kk[0] for kk, x in zip(key, c) if x))}")
