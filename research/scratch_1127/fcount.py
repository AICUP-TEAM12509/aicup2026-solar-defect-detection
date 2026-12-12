"""Does a pool's precision depend on how many current hotspots its frame already has? (per-frame quota idea)"""
exec(open("gptchk.py", encoding="utf-8").read().split("rk = lambda")[0])
from collections import Counter
fk = [kk[0] for kk in key]
nc = Counter(k for k, c in zip(fk, cur) if c); ntop = Counter(k for k, t in zip(fk, top) if t)
fr = sorted(set(fk)); cnt = np.array([nc[k] for k in fr])
print("cur hot per colour frame pct", np.percentile(cnt, [0, 10, 25, 50, 75, 90, 100]), "| frames with 0:", (cnt == 0).sum(), "1-2:", ((cnt >= 1) & (cnt <= 2)).sum())
C = np.array([nc[k] for k in fk]); R = np.array([nc[k] / max(ntop[k], 1) for k in fk])
rk = lambda a: np.argsort(np.argsort(a))
print("\npool  n(top) prec%  medFrameCnt  share cnt<=3  medRatio(cur/top)")
rows = []
for n, (m, p) in pools.items():
    t = m & top
    if t.sum() < 20: continue
    # for delete pools the module itself counts in C; use C minus own membership for comparability
    own = cur[t].astype(int)
    cc = C[t] - own
    rows.append((n, t.sum(), p, np.median(cc), (cc <= 3).mean(), np.median(R[t])))
for r in sorted(rows, key=lambda r: r[2]): print(f"{r[0]:5s} {r[1]:6d} {r[2]:5.1f} {r[3]:9.1f} {r[4]:11.2f} {r[5]:12.3f}")
a = np.array(rows, dtype=object)
for j, nm in [(3, "medCnt"), (4, "share<=3"), (5, "ratio")]:
    print(nm, "spearman vs prec", round(float(np.corrcoef(rk(a[:, 2].astype(float)), rk(a[:, j].astype(float)))[0, 1]), 2))
