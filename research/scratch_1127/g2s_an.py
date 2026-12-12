exec(open("a2pool2.py", encoding="utf-8").read().split('print(f"{\'pool\'')[0])
core = np.nan_to_num(feat["core"], nan=999.)
pools["g2s"] = (np.array([kk in ld("ed_g2s.json") for kk in key]), 0.0)
g2l = np.array([kk in ld("ed_g2l.json") for kk in key])
for nm, m in (("gdp", pools["gdp"][0]), ("g2s", pools["g2s"][0]), ("g2l", g2l)):
    d = drop[m]; print(f"{nm:4s} n {m.sum():4d} | drop >=30 {np.mean(d>=30):.2f} 25-30 {np.mean((d>=25)&(d<30)):.2f} 20-25 {np.mean((d>=20)&(d<25)):.2f} <20 {np.mean(d<20):.2f} | s8 med {np.median(s8[m]):.3f} s8>=.05 {np.mean(s8[m]>=.05):.2f} | core<=30 {np.mean(core[m]<=30):.2f} | gxt {np.mean(gx[m]):.2f}")
print("all pools (prec, n, share drop>=30, share drop 20-30, s8 median):")
for n, (m, p) in sorted(pools.items(), key=lambda x: x[1][1]):
    if m.sum() < 15: continue
    d = drop[m & top]
    if len(d) < 10: continue
    print(f"  {n:8s} {p:5.1f} n {m.sum():4d} >=30 {np.mean(d>=30):.2f} 20-30 {np.mean((d>=20)&(d<30)):.2f} <20 {np.mean(d<20):.2f} s8 {np.median(s8[m]):.3f}")
print("\nremaining unlabelled top modules (not gdc hotspot, not in g2s/g2l):")
gdc = L("gdc"); ishot = np.array([gdc[k][i]["label"] == "hotspot" for k, i in key])
rest = top & ~ishot & ~pools["g2s"][0] & ~g2l
for lo, hi in ((30, 999), (25, 30), (20, 25), (15, 20), (10, 15)):
    m = rest & (drop >= lo) & (drop < hi); print(f"  drop {lo}-{hi}: n {m.sum()} gxt {np.sum(m & gx)} s8>=.15 {np.sum(m & (s8 >= .15))}")
print("ir colour modules", len(key), "top", top.sum(), "gdc hot", ishot.sum())
