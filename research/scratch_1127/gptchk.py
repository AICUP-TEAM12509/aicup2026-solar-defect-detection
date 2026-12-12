"""GPT 11-25 hypotheses B/C on LB pools: med_z (dark module w/ bright spot vs whole-warm), hot-area fraction, area decay n240/n250."""
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.nan_to_num(np.array([e8.get(kk, np.nan) for kk in key]), nan=0.0); top = rel >= .98
G = 1337; Sf = lambda P_, F1: F1 * (P_ + G) / 2
ld = lambda f, a="add": {tuple(x[:2]) for x in json.load(open(f, encoding="utf-8"))[a]}
pools["gsw"] = (np.array([kk in ld("ed_gsw.json") for kk in key]), 27.5)
pools["gin"] = (np.array([kk in ld("ed_gin.json", "del") for kk in key]), (Sf(1613, .47566) - Sf(1466, .46008)) / 147 * 100)
names = list(pools)
gswf = L("gsw"); cur = P(lambda k, i: H(gswf, k, i))
F2 = {(q["k"], q["i"]): q for q in F}
n240 = np.array([X[kk]["n240"] for kk in key])
feat = dict(medz=np.array([F2[kk]["med_z"] for kk in key]), pkz=np.array([F2[kk]["pk_z"] for kk in key]),
            ctz=np.array([F2[kk]["ct_z"] for kk in key]), f250=n250 / np.maximum(area, 1), f240=n240 / np.maximum(area, 1),
            dec=(n250 + .5) / (n240 + .5), n250=n250.astype(float), area=area.astype(float), relv=rel)
rk = lambda a: np.argsort(np.argsort(a))
for fn, v in feat.items():
    v = np.nan_to_num(v.astype(float), nan=np.nanmedian(v))
    cp, md = [], []
    for n in names:
        m, p = pools[n]; t = m & top
        if t.sum() < 20: continue
        cp.append(p / top[m].mean()); md.append(np.median(v[t]))
    q = np.percentile(v[top & cur], [33.3, 66.7])
    bins = [top & (v < q[0]), top & (v >= q[0]) & (v < q[1]), top & (v >= q[1])]
    # control for detector score: split each tercile by s8 >= .15
    b6 = [b & (s8 >= .15) for b in bins] + [b & (s8 < .15) for b in bins]
    rows, y, w = [], [], []
    for n in names:
        m, p = pools[n]; t = m & top
        if t.sum() < 20: continue
        rows.append([np.mean(b[t]) for b in b6]); y.append(p / 100 / top[m].mean()); w.append(np.sqrt(t.sum()))
    A, y, w = np.array(rows), np.array(y), np.array(w); s, _ = nnls(A * w[:, None], y * w)
    rms = np.sqrt(np.average((A @ s - y) ** 2, weights=w ** 2))
    print(f"{fn:5s} spearman(cond, pool median) {np.corrcoef(rk(cp), rk(md))[0, 1]:+.2f} | terciles(cur) {q.round(3)} | fit hi-s8 {s[:3].round(2)} lo-s8 {s[3:].round(2)} rms {rms:.3f} | cur per cell {[int((b & cur).sum()) for b in b6]}")
