exec(open("a2pool2.py", encoding="utf-8").read().split('print(f"{\'pool\'')[0])
core = np.nan_to_num(feat["core"], nan=999.); sig = np.nan_to_num(feat["sig"], nan=8.)
gd = pools["gdp"][0]; g2s = np.array([kk in ld("ed_g2s.json") for kk in key])
rest = top & ~cur & ~gd & ~g2s
for nm, m in (("a: drop15-20 core<=30", rest & (drop >= 15) & (drop < 20) & (core <= 30)),
              ("b: drop<15 core<=30 sig<=3", rest & (drop < 15) & (core <= 30) & (sig <= 3)),
              ("b2: drop<15 core<=30 sig<=2", rest & (drop < 15) & (core <= 30) & (sig <= 2)),
              ("g20 large core (not sent)", g20 & ~g2s), ("rest total", rest)):
    t = m; f = lambda v: np.nanmedian(v[t]) if t.sum() else np.nan
    print(f"{nm:30s} n {m.sum():5d} frames {len(set(kk[0] for kk, x in zip(key, m) if x)):4d} | drop {f(drop):5.1f} amp {f(feat['amp']):5.1f} core {f(core):4.0f} sig<=3 {np.mean(sig[t] <= 3) if t.sum() else 0:.2f} s8 {f(s8):.3f}")
