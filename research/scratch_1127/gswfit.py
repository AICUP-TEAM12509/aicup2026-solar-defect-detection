"""After gsw LB (+74 top modules, measured ~27.5%): refit top-only precision by s8 bin / edge; predict x1t and g8wm."""
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.nan_to_num(np.array([e8.get(kk, np.nan) for kk in key]), nan=0.0); top = rel >= .98; edge = np.nan_to_num(sx, nan=0) >= .75
ld = lambda f: {tuple(a[:2]) for a in json.load(open(f, encoding="utf-8"))["add"]}
x1t, gsw = ld("ed_x1t.json"), ld("ed_gsw.json")
g8wm = L("g8wm"); wm = P(lambda k, i: H(g8wm, k, i) and not H(g8pw, k, i))
pools["gsw"] = (np.array([kk in gsw for kk in key]), 27.5)
names = list(pools)
xt = np.array([kk in x1t for kk in key])
G = 1337
def sres(P_, F1): return F1 * (P_ + G) / 2
print("gsw S", round(sres(1613, .47566) - sres(1539, .47376), 1), "of 74")
# top-only conditional precision per pool (pool precision / top fraction), keep only pools with top members
print(f"{'pool':6s} {'n':>5s} {'ntop':>5s} {'cond':>5s} {'s8 med':>6s} {'edge':>5s} {'inw':>5s}")
for n in names:
    m, p = pools[n]; t = m & top
    if t.sum() == 0: continue
    print(f"{n:6s} {m.sum():5d} {t.sum():5d} {p / max(top[m].mean(), 1e-9):5.1f} {np.median(s8[t]):6.3f} {edge[t].mean():5.2f} {(t & inw).sum():5d}")
for nm_, m in (("x1t", xt), ("g8wm", wm)):
    print(f"{nm_:6s} n {m.sum()} top {(m & top).sum()} s8 med {np.median(s8[m]):.3f} pct {np.percentile(s8[m], [10, 25, 75, 90]).round(3)} edge {edge[m].mean():.2f}")
    print("   overlap with pools:", {n: int((m & pools[n][0]).sum()) for n in names if (m & pools[n][0]).sum()})
# NNLS on top modules only: bins of s8 x edge
B = [(0, .05), (.05, .10), (.10, .15), (.15, .25), (.25, .5), (.5, 9)]
bins, lab = [], []
for lo_, hi_ in B:
    for e in (False, True):
        bins.append(top & (s8 >= lo_) & (s8 < hi_) & (edge == e)); lab.append(f"{lo_}-{hi_}{'E' if e else 'I'}")
def fitc(bins, lab):
    rows, y, w = [], [], []
    for n in names:
        m, p = pools[n]; t = m & top
        if t.sum() < 20: continue
        rows.append([np.mean(b[t]) for b in bins]); y.append(p / 100 / top[m].mean()); w.append(np.sqrt(t.sum()))
    A, y, w = np.array(rows), np.array(y), np.array(w); s, _ = nnls(A * w[:, None], y * w)
    print("fit:", dict(zip(lab, np.round(s, 2))))
    print("resid:", np.round((A @ s - y) * 100, 1))
    return s
s = fitc(bins, lab)
for nm_, m in (("x1t", xt), ("g8wm", wm), ("g8pw colour hot", inw & top)):
    pr = sum(s[j] * (bins[j] & m).sum() for j in range(len(bins))) / max((m & top).sum(), 1)
    print(f"pred {nm_}: {pr:.3f} over {(m & top).sum()}")
B2 = [(0, .05), (.05, .10), (.10, .15), (.15, .25), (.25, 9)]
b2 = [top & (s8 >= a) & (s8 < b) for a, b in B2]; s2 = fitc(b2, [f"{a}-{b}" for a, b in B2])
for nm_, m in (("x1t", xt), ("g8wm", wm)):
    pr = sum(s2[j] * (b2[j] & m).sum() for j in range(len(b2))) / max((m & top).sum(), 1)
    print(f"pred2 {nm_}: {pr:.3f}")
