"""GPT A1: frame crowding Cf = share of a frame's colour modules passing the 98% rule; table by Cf bin + pool check."""
exec(open("gptchk.py", encoding="utf-8").read().split("rk = lambda")[0])
from collections import defaultdict
fk = np.array([kk[0] for kk in key])
nf = defaultdict(int); nt = defaultdict(int)
for kk, t in zip(key, top): nf[kk[0]] += 1; nt[kk[0]] += int(t)
Cf = np.array([nt[k] / nf[k] for k in fk])
fr = sorted(nf); cfr = np.array([nt[k] / nf[k] for k in fr])
print("frames", len(fr), "| Cf pct", np.percentile(cfr, [0, 10, 25, 50, 75, 90, 100]).round(2))
hi = s8 >= .15
print("bin      frames  mods  cur&s8>=.15  cur&s8<.15  top&~cur  cur/frame")
for a, b in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
    m = (Cf >= a) & (Cf < b); nfr = int(((cfr >= a) & (cfr < b)).sum())
    print(f"{a:.1f}-{min(b,1):.1f}  {nfr:6d} {m.sum():5d}  {(m & cur & hi).sum():10d}  {(m & cur & ~hi).sum():10d}  {(m & top & ~cur).sum():8d}  {(m & cur).sum() / max(nfr, 1):6.1f}")
print("\npool  n(top)  prec%  meanCf  share Cf>=.6")
rows = []
for n, (m, p) in pools.items():
    t = m & top
    if t.sum() < 20: continue
    rows.append((n, t.sum(), p, Cf[t].mean(), (Cf[t] >= .6).mean()))
for r in sorted(rows, key=lambda r: r[2]): print(f"{r[0]:5s} {r[1]:6d} {r[2]:6.1f} {r[3]:7.3f} {r[4]:8.2f}")
rr = np.array([r[2] for r in rows]); cc = np.array([r[3] for r in rows])
rk = lambda a: np.argsort(np.argsort(a))
print("spearman(prec, meanCf)", round(float(np.corrcoef(rk(rr), rk(cc))[0, 1]), 2))
# saturation: share of modules whose max is at the very top (mx >= 254) and concentration
sat = mx >= 254
print("\nmods with mx>=254:", sat.sum(), "| among cur", (sat & cur).sum(), "| frames where >=50% of top modules have mx>=254:",
      sum(1 for k in fr if nt[k] and np.mean([s for kk, s in zip(key, sat) if kk[0] == k and top[key.index(kk)]]) >= .5) if False else "skip")
json.dump({"Cf": {k: nt[k] / nf[k] for k in fr}}, open("crowd.json", "w"))
