exec(open("a2an.py", encoding="utf-8").read().split("hi = s8 >= .15")[0])
drop = np.nan_to_num(feat["drop"], nan=0.0)
gxt = ld("ed_gxt.json"); gx = np.array([kk in gxt for kk in key]); gdp = ld("ed_gdp.json"); gd = np.array([kk in gdp for kk in key])
cand = top & ~cur
print("modules", len(key), "top", top.sum(), "cur", cur.sum(), "cand", cand.sum(), "gdp", gd.sum(), "gxt", gx.sum())
for lo, hi in ((30, 999), (25, 30), (20, 25), (15, 20), (10, 15), (0, 10), (-999, 0)):
    b = cand & (drop >= lo) & (drop < hi)
    print(f"drop [{lo},{hi}): cand {b.sum():4d} | in gxt {(b & gx).sum():4d} | in gdp {(b & gd).sum():4d} | rest {(b & ~gx & ~gd).sum():4d} | s8 median {np.median(s8[b]) if b.sum() else 0:.3f}")
print("current hotspots drop pct", np.percentile(drop[cur & top], [25, 50, 75]).round(1), "| gdp", np.percentile(drop[gd], [10, 50, 90]).round(1))
