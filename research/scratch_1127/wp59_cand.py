exec(open("wp59_loo.py", encoding="utf-8").read().split('hi = s8 >= .15')[0])
v = np.nan_to_num(V["n_p95"], nan=99.0); lo8 = s8 < .15
for q in (1.05, 1.20, 1.52):
    for prot in (False, True):
        D = gl & top & lo8 & (v < q) & (~(drop >= 30) if prot else True)
        comp = {n: int((D & m).sum()) for n, (m, p) in pools.items() if (D & m).sum()}
        pv = None
        print(f"q {q:.2f} protect-drop30 {prot!s:5s} n {D.sum():4d} | drop>=30 share {np.mean(drop[D] >= 30):.2f} | pools {comp}")
    # frame guard: frames that would lose all hotspots
    D = gl & top & lo8 & (v < q); ks = {}
    for (k, i), d_, g_ in zip(key, D, gl): ks.setdefault(k, [0, 0]); ks[k][0] += g_; ks[k][1] += d_
    print("   frames emptied", sum(1 for a, b in ks.values() if a and a == b))
