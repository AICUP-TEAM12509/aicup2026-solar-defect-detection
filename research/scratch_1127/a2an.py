exec(open("gptchk.py", encoding="utf-8").read().split("rk = lambda")[0])
A = {(o["k"], o["i"]): o for o in json.load(open("a2grad.json"))}
g = lambda f: np.array([A[kk][f] if kk in A and A[kk].get(f) is not None else np.nan for kk in key], float)
feat = dict(dbic=g("dbic"), amp=g("amp"), drop=g("drop"), sig=g("sig"), core=g("core"))
rk = lambda a: np.argsort(np.argsort(a))
hi = s8 >= .15
print("coverage among cur&top", np.isfinite(feat["dbic"][cur & top]).mean().round(3))
for fn, v in feat.items():
    vv = np.nan_to_num(v, nan=np.nanmedian(v))
    q = np.percentile(vv[top & cur], [33.3, 66.7])
    rows = []
    for n, (m, p) in pools.items():
        t = m & top
        if t.sum() < 20: continue
        rows.append((n, p / top[m].mean(), np.median(vv[t]), np.mean(vv[t] < q[0])))
    pr = np.array([r[1] for r in rows]); md = np.array([r[2] for r in rows]); lo = np.array([r[3] for r in rows])
    print(f"{fn:5s} terciles {q.round(2)} | spearman(prec, median) {np.corrcoef(rk(pr), rk(md))[0,1]:+.2f} | spearman(prec, share low tercile) {np.corrcoef(rk(pr), rk(lo))[0,1]:+.2f}")
    print("      ", " ".join(f"{r[0]}:{r[2]:.1f}/{r[3]:.2f}" for r in sorted(rows, key=lambda r: r[1])))
print("cur hi-s8 dbic pct", np.nanpercentile(feat["dbic"][cur & top & hi], [10, 25, 50, 75, 90]).round(1),
      "| top&~cur dbic pct", np.nanpercentile(feat["dbic"][top & ~cur], [10, 25, 50, 75, 90]).round(1))
