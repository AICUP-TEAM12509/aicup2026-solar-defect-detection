exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
lo = rel < .98; top = ~lo; d15 = m4 >= .15; sf = n250 / np.maximum(area, 1)
def fitq(bins, sel):
    A = np.array([[np.mean(b[pools[n][0]]) for b in bins] for n in sel]); y = np.array([pools[n][1] / 100 for n in sel])
    w = np.sqrt([pools[n][0].sum() for n in sel]); s, _ = nnls(A * w[:, None], y * w); return s, np.sqrt(np.average((A @ s - y) ** 2, weights=w ** 2))
for c in (10, 20, 30, 60, 100):
    big = n250 >= c; bins = [lo, top & ~d15 & ~big, top & ~d15 & big, top & d15 & ~big, top & d15 & big]
    s, r = fitq(bins, names); loo = [fitq(bins, [m for m in names if m != x])[0][4] for x in names]
    print(f"n250>={c:3d}: p {np.round(s, 2)} rms {r:.3f} | hot in d15&big {int((inw & top & d15 & big).sum())} | LOO p(d15&big) {np.round(loo, 2)}")
for c in (.02, .05, .1):
    big = sf >= c; bins = [lo, top & ~d15 & ~big, top & ~d15 & big, top & d15 & ~big, top & d15 & big]
    s, r = fitq(bins, names); loo = [fitq(bins, [m for m in names if m != x])[0][4] for x in names]
    print(f"sf>={c}: p {np.round(s, 2)} rms {r:.3f} | hot in d15&big {int((inw & top & d15 & big).sum())} | LOO {np.round(loo, 2)}")
# pool composition in the d15&big(n250>=30) cell
big = n250 >= 30
print("share of each pool in d15&big:", {n: round(float(np.mean((top & d15 & big)[pools[n][0]])), 2) for n in names})
print("share of each pool in d15&small:", {n: round(float(np.mean((top & d15 & ~big)[pools[n][0]])), 2) for n in names})
