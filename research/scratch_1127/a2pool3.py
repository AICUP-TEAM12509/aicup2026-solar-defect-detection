exec(open("a2pool2.py", encoding="utf-8").read().split('print(f"{\'pool\'')[0])
sig = np.nan_to_num(feat["sig"], nan=8.); core = np.nan_to_num(feat["core"], nan=999.)
gd = pools["gdp"][0]
print("sig values in top", np.unique(sig[top], return_counts=True))
for nm, m in (("gdp", gd), ("a15&top", pools["a15"][0] & top), ("g20 new", g20), ("next15-20", top & ~cur & (drop >= 15) & (drop < 20) & ~gx)):
    print(nm, m.sum(), "sig<=3", int((m & (sig <= 3)).sum()), "sig5", int((m & (sig == 5)).sum()), "sig8", int((m & (sig == 8)).sum()), "sig0/1/2", int((m & (sig < 3)).sum()),
          "| core<=30", int((m & (core <= 30)).sum()), "30-60", int((m & (core > 30) & (core <= 60)).sum()), ">60", int((m & (core > 60)).sum()))
# within LB pools: precision vs share of sig<=3 and core<=30
rows = []
for n, (m, p) in pools.items():
    t = m & top
    if t.sum() < 15: continue
    rows.append((n, p, np.mean(sig[t] <= 3), np.mean(core[t] <= 30), np.mean((sig[t] <= 5) & (core[t] <= 40))))
rk = lambda a: np.argsort(np.argsort(a)); A = np.array([r[1:] for r in rows])
print("spearman prec vs share sig<=3", np.corrcoef(rk(A[:, 0]), rk(A[:, 1]))[0, 1].round(2), "| core<=30", np.corrcoef(rk(A[:, 0]), rk(A[:, 2]))[0, 1].round(2), "| sig<=5&core<=40", np.corrcoef(rk(A[:, 0]), rk(A[:, 3]))[0, 1].round(2))
for r in sorted(rows, key=lambda r: r[1]): print(f"   {r[0]:6s} {r[1]:5.1f}% sig<=3 {r[2]:.2f} core<=30 {r[3]:.2f} both {r[4]:.2f}")
