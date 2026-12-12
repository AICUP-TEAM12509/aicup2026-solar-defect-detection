exec(open("wp59_loo.py", encoding="utf-8").read().split('hi = s8 >= .15')[0])
v = np.nan_to_num(V["n_p95"], nan=99.0); lo8 = s8 < .15
sets = {"r9l": gl & top & lo8 & (v < 1.20), "r9h": gl & top & ~lo8 & (v < 1.05)}
for n, m in sets.items():
    # order: within each frame, highest n_p95 first (so the TEXT guard keeps the most plausible one)
    idx = sorted(np.flatnonzero(m), key=lambda j: (key[j][0], -v[j]))
    json.dump({"del": [[key[j][0], int(key[j][1])] for j in idx]}, open(f"ed_{n}.json", "w", encoding="utf-8"))
    print(n, m.sum(), "s8 med %.3f drop>=30 %.2f blobz>=8 n/a" % (np.median(s8[m]), np.mean(drop[m] >= 30)))
print("overlap", (sets["r9l"] & sets["r9h"]).sum())
