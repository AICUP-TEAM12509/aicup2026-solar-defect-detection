"""Test colour frames: fraction of modules at frame top (ftop) and our hotspot count; does pool precision depend on ftop?"""
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
import collections
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.nan_to_num(np.array([e8.get(kk, np.nan) for kk in key]), nan=0.0); top = rel >= .98
G = 1337; Sf = lambda P_, F1: F1 * (P_ + G) / 2
ld = lambda f, a="add": {tuple(x[:2]) for x in json.load(open(f, encoding="utf-8"))[a]}
pools["gsw"] = (np.array([kk in ld("ed_gsw.json") for kk in key]), 27.5)
pools["gin"] = (np.array([kk in ld("ed_gin.json", "del") for kk in key]), (Sf(1613, .47566) - Sf(1466, .46008)) / 147 * 100)
names = list(pools)
gswf = L("gsw"); cur = P(lambda k, i: H(gswf, k, i))
kf = np.array([k for k, i in key]); frames = sorted(set(kf))
ft = {k: top[kf == k].mean() for k in frames}; nm = {k: (kf == k).sum() for k in frames}; nh = {k: cur[kf == k].sum() for k in frames}
ftop = np.array([ft[k] for k in kf])
v = np.array([ft[k] for k in frames]); print("test colour frames", len(frames), "ftop pct", np.percentile(v, [10, 25, 50, 75, 90]).round(2))
print("modules/frame pct", np.percentile([nm[k] for k in frames], [10, 50, 90]), "| our hot/frame pct", np.percentile([nh[k] for k in frames], [10, 25, 50, 75, 90]), "frames with 0 hot", sum(nh[k] == 0 for k in frames))
for a, b in ((0, .2), (.2, .35), (.35, .5), (.5, .7), (.7, 1.01)):
    fs = [k for k in frames if a <= ft[k] < b]; m = np.isin(kf, fs)
    print(f"ftop [{a},{b}): frames {len(fs):3d} modules {m.sum():5d} our hot {int((m & cur).sum()):4d} top {int((m & top).sum()):5d} hot/top {((m & cur).sum() / max((m & top).sum(), 1)):.2f}")
print(f"{'pool':6s} {'cond':>5s} {'ftop med':>8s}")
cp, fm_ = [], []
for n in names:
    m, p = pools[n]; t = m & top
    if t.sum() < 20: continue
    c = p / top[m].mean(); cp.append(c); fm_.append(np.median(ftop[t])); print(f"{n:6s} {c:5.1f} {np.median(ftop[t]):8.2f} {np.mean(ftop[t] > .5):.2f}")
rk = lambda a: np.argsort(np.argsort(a)); print("spearman(cond, ftop med)", round(float(np.corrcoef(rk(cp), rk(fm_))[0, 1]), 2))
B = [(0, .3), (.3, .45), (.45, .6), (.6, 1.01)]
bins = [top & (ftop >= a) & (ftop < b) for a, b in B]
rows, y, w, nn = [], [], [], []
for n in names:
    m, p = pools[n]; t = m & top
    if t.sum() < 20: continue
    rows.append([np.mean(b[t]) for b in bins]); y.append(p / 100 / top[m].mean()); w.append(np.sqrt(t.sum())); nn.append(n)
A, y, w = np.array(rows), np.array(y), np.array(w); s, _ = nnls(A * w[:, None], y * w)
print("ftop-bin fit", dict(zip([f"{a}-{b}" for a, b in B], np.round(s, 2))), "resid", dict(zip(nn, np.round((A @ s - y) * 100, 1))))
print("cur hot per ftop bin", [int((b & cur).sum()) for b in bins])
