"""Does a substring-shaped heat pattern explain the LB pools (x1 31% vs x2 8%, hwE 29% vs hwI 17%)?"""
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
SF = {(r["k"], r["i"]): r for r in json.load(open("stripf.json"))}
fm = {(r["k"], r["i"]): r["mx"] / max(r["rel"], 1e-6) for r in json.load(open("topx.json"))}
def feats(kk):
    r = SF[kk]; f = fm[kk]; sm = np.array(r["sm"]); lm = np.array(r["lm"])
    o = np.argsort(sm)
    return dict(sc=(sm[o[2]] - sm[o[1]]) / f,  # hottest strip above the 2nd: one substring hot
                sc2=(sm[o[2]] - sm[o[0]]) / f, pos=int(o[2] != 1),  # hottest strip at an outer side
                lc=(lm.max() - np.median(lm)) / f, mean=r["mean"] / f, ct=(r["mx"] - r["md"]) / f)
FT = {kk: feats(kk) for kk in key}
A = lambda n: np.array([FT[kk][n] for kk in key])
sc, sc2, pos, lc, mn, ct = A("sc"), A("sc2"), A("pos"), A("lc"), A("mean"), A("ct")
top = rel >= .98
print(f"{'pool':6s} {'cond%':>6s} {'n':>5s} | {'sc med':>6s} {'sc>.05':>6s} {'sc>.1':>6s} {'outer':>6s} {'lc med':>6s} {'mean':>6s} {'ct':>6s}")
cp, ms = [], []
for n in names:
    m, p = pools[n]; t = m & top
    if not t.any(): continue
    c = p / top[m].mean(); cp.append(c); ms.append(np.median(sc[t]))
    print(f"{n:6s} {c:6.1f} {t.sum():5d} | {np.median(sc[t]):6.3f} {np.mean(sc[t] > .05):6.2f} {np.mean(sc[t] > .1):6.2f} {np.mean(pos[t]):6.2f} {np.median(lc[t]):6.3f} {np.median(mn[t]):6.3f} {np.median(ct[t]):6.3f}")
rk = lambda a: np.argsort(np.argsort(a))
print("spearman(cond, sc med)", round(float(np.corrcoef(rk(cp), rk(ms))[0, 1]), 2))
for nm_, m in (("g8pw hot", inw & top), ("nonhot top", ~inw & top), ("nonhot all", ~inw)):
    print(f"{nm_:10s} n {m.sum():5d} sc pct {np.percentile(sc[m], [25, 50, 75, 90, 97]).round(3)} | sc>.05 {int((m & (sc > .05)).sum())} sc>.1 {int((m & (sc > .1)).sum())} sc>.15 {int((m & (sc > .15)).sum())}")
np.save("strip_sc.npy", np.column_stack([sc, sc2, pos, lc, mn, ct]))
