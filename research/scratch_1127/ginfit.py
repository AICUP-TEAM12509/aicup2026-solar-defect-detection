"""After gin LB (deleting 147 interior low-s8 from gsw): refit with gsw + gin pools, predict x1t / g8wm."""
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.nan_to_num(np.array([e8.get(kk, np.nan) for kk in key]), nan=0.0); top = rel >= .98; edge = np.nan_to_num(sx, nan=0) >= .75
G = 1337; Sf = lambda P_, F1: F1 * (P_ + G) / 2
sg, sn = Sf(1613, .47566), Sf(1466, .46008)
print("gin removed S", round(sg - sn, 1), "of 147 ->", round((sg - sn) / 147 * 100, 1), "%")
ld = lambda f, a="add": {tuple(x[:2]) for x in json.load(open(f, encoding="utf-8"))[a]}
pools["gsw"] = (np.array([kk in ld("ed_gsw.json") for kk in key]), 27.5)
pools["gin"] = (np.array([kk in ld("ed_gin.json", "del") for kk in key]), (sg - sn) / 147 * 100)
names = list(pools)
xt = np.array([kk in ld("ed_x1t.json") for kk in key]); g8wm = L("g8wm"); wm = P(lambda k, i: H(g8wm, k, i) and not H(g8pw, k, i))
gin = pools["gin"][0]
for a, b in ((0, .05), (.05, .15), (.15, .25)):
    c = gin & (s8 >= a) & (s8 < b); print(f"gin s8 [{a},{b}): {c.sum()} x2 {int((c & pools['x2'][0]).sum())} a15 {int((c & pools['a15'][0]).sum())} gsw {int((c & pools['gsw'][0]).sum())} prop {int((c & pools['prop'][0]).sum())}")
def fitc(bins, lab, use=None):
    rows, y, w, nm = [], [], [], []
    for n in names:
        m, p = pools[n]; t = m & top
        if t.sum() < 20 or (use and n not in use): continue
        rows.append([np.mean(b[t]) for b in bins]); y.append(p / 100 / top[m].mean()); w.append(np.sqrt(t.sum())); nm.append(n)
    A, y, w = np.array(rows), np.array(y), np.array(w); s, _ = nnls(A * w[:, None], y * w)
    print("fit:", dict(zip(lab, np.round(s, 2)))); print("resid:", dict(zip(nm, np.round((A @ s - y) * 100, 1))))
    return s
for B in ([(0, .05), (.05, .10), (.10, .15), (.15, .25), (.25, 9)], [(0, .03), (.03, .08), (.08, .15), (.15, .25), (.25, 9)]):
    bins = [top & (s8 >= a) & (s8 < b) for a, b in B]; s = fitc(bins, [f"{a}-{b}" for a, b in B])
    for nm_, m in (("x1t", xt), ("g8wm", wm)):
        print(f"  pred {nm_}: {sum(s[j] * (bins[j] & m).sum() for j in range(len(bins))) / m.sum():.3f}")
    bE = [b & edge for b in bins] + [b & ~edge for b in bins]; sE = fitc(bE, [f"{a}-{b}E" for a, b in B] + [f"{a}-{b}I" for a, b in B])
    for nm_, m in (("x1t", xt), ("g8wm", wm)):
        print(f"  predE {nm_}: {sum(sE[j] * (bE[j] & m).sum() for j in range(len(bE))) / m.sum():.3f}")
