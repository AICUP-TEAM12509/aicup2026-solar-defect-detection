"""Cell W = top & s8>=.15 & whole-warm (medz >= cur 2/3 tercile). Pool membership + leave-one-pool-out fits."""
exec(open("gptchk.py", encoding="utf-8").read().split("rk = lambda")[0])
for fn, thr in (("medz", .757), ("f250", .025), ("n250", 49)):
    v = feat[fn]; hi = s8 >= .15
    cells = [top & hi & (v < thr), top & hi & (v >= thr), top & ~hi & (v < thr), top & ~hi & (v >= thr)]
    lab = ["hiS-cool", "hiS-WARM", "loS-cool", "loS-warm"]
    print(f"== {fn} >= {thr}: cur per cell", [int((c & cur).sum()) for c in cells])
    nm, rows, y, w = [], [], [], []
    for n in names:
        m, p = pools[n]; t = m & top
        if t.sum() < 20: continue
        nm.append(n); rows.append([np.mean(c[t]) for c in cells]); y.append(p / 100 / top[m].mean()); w.append(np.sqrt(t.sum()))
        print(f"   {n:6s} cond {y[-1] * 100:5.1f} ntop {t.sum():4d} share {np.round(rows[-1], 2)}")
    A, y, w = np.array(rows), np.array(y), np.array(w)
    s, _ = nnls(A * w[:, None], y * w); print("   full fit", dict(zip(lab, s.round(2))))
    for j in range(len(nm)):
        mk = np.arange(len(nm)) != j; sj, _ = nnls(A[mk] * w[mk, None], y[mk] * w[mk])
        print(f"   drop {nm[j]:6s} -> {dict(zip(lab, sj.round(2)))} | predicted dropped pool {A[j] @ sj * 100:5.1f} vs {y[j] * 100:5.1f}")
