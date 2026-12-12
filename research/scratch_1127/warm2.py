exec(open("gptchk.py", encoding="utf-8").read().split("rk = lambda")[0])
T = json.load(open("trtop2.json")); th = [r for r in T if r["hot"]]; tn = [r for r in T if not r["hot"] and r["rel"] >= .98 and r["anyhot"]]
medz = feat["medz"]; f250 = feat["f250"]
for thr in (0.25, 0.5, 0.757, 1.0, 1.5, 2.0):
    hi = s8 >= .15
    cells = [top & hi & (medz < thr), top & hi & (medz >= thr), top & ~hi & (medz < thr), top & ~hi & (medz >= thr)]
    rows, y, w = [], [], []
    for n in names:
        m, p = pools[n]; t = m & top
        if t.sum() < 20: continue
        rows.append([np.mean(c[t]) for c in cells]); y.append(p / 100 / top[m].mean()); w.append(np.sqrt(t.sum()))
    A, y, w = np.array(rows), np.array(y), np.array(w); s, _ = nnls(A * w[:, None], y * w)
    lo_ = [nnls(np.delete(A, j, 0) * np.delete(w, j)[:, None], np.delete(y, j) * np.delete(w, j))[0][1] for j in range(len(y))]
    print(f"medz>={thr}: cur hiS-WARM {int((cells[1] & cur).sum()):4d} | fit {s.round(2)} | LOO hiS-WARM max {max(lo_):.2f} | train hot frac >=thr {np.mean([r['medz'] >= thr for r in th]):.3f} train top non-hot frac {np.mean([r['medz'] >= thr for r in tn]):.3f}")
W = top & cur & (s8 >= .15) & (medz >= .757)
print("overlap medz-W with f250>=.025:", int((W & (f250 >= .025)).sum()), "of", W.sum())
print("W s8 pct", np.percentile(s8[W], [10, 50, 90]).round(3), "| pools", {n: int((W & pools[n][0]).sum()) for n in names if (W & pools[n][0]).sum()})
kf = np.array([k for k, i in key]); print("W frames", len(set(kf[W])))
