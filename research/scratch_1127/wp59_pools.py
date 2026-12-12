exec(open("cam_pool.py", encoding="utf-8").read().split('print("gated pool')[0])
W5 = {(r["k"], r["i"]): r for r in json.load(open("wp59_test.json"))}
gdl = L("gdl"); nhot = lambda d: sum(o["label"] == "hotspot" for v in d.values() for o in v)
Sf2 = lambda P_, F1: F1 * (P_ + 1337) / 2
pg = {n: nhot(L(n)) for n in ("gdc", "g2s", "w5t", "gdl")}; print("hot counts", pg)
E5 = ld("ed_w5t.json"); w5t = np.array([kk in E5 for kk in key]); G2, GC = L("g2s"), L("gdc"); g2s = np.array([H(G2, k, i) and not H(GC, k, i) for k, i in key])
pools["w5t"] = (w5t, (Sf2(pg["w5t"], .49460) - Sf2(pg["gdl"], .49839)) / max(w5t.sum(), 1) * 100)
pools["g2s"] = (g2s, (Sf2(pg["g2s"], .46737) - Sf2(pg["gdc"], .49839)) / max(g2s.sum(), 1) * 100)
print({n: (int(m.sum()), round(p, 1)) for n, (m, p) in pools.items()})
fs = ["n_pk", "n_a3", "n_sh", "n_shz", "n_p95", "n_pkraw", "f_pk", "f_sh", "f_pkraw", "rmax"]
V = {f: np.array([W5[kk][f] if kk in W5 else np.nan for kk in key], float) for f in fs}
rk = lambda a: np.argsort(np.argsort(a)); names = [n for n in pools if (pools[n][0] & top).sum() >= 20]
print("coverage nan", {f: round(float(np.isnan(V[f][top]).mean()), 3) for f in fs})
cp = np.array([pools[n][1] / top[pools[n][0]].mean() for n in names])
print("pools (cond prec):", " ".join(f"{n}:{c:.0f}" for n, c in sorted(zip(names, cp), key=lambda x: x[1])))
for f in fs:
    v = np.nan_to_num(V[f], nan=np.nanmedian(V[f])); md = np.array([np.median(v[pools[n][0] & top]) for n in names])
    hi = np.percentile(v[top], 75); sh = np.array([np.mean(v[pools[n][0] & top] >= hi) for n in names])
    print(f"{f:8s} spearman(cond prec, median) {np.corrcoef(rk(cp), rk(md))[0,1]:+.2f}  (share top-quartile) {np.corrcoef(rk(cp), rk(sh))[0,1]:+.2f} |",
          " ".join(f"{n}:{m:.2f}" for n, m in sorted(zip(names, md), key=lambda x: pools[x[0]][1] / top[pools[x[0]][0]].mean())))
