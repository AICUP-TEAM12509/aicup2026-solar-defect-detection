"""Analyse det_touch.json: s8 recomputed, s8 from boxes touching frame-top pixels; pools; frame p99.9 stats."""
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
DT = json.load(open("det_touch.json")); R_ = {(r["k"], r["i"]): r for r in DT["rows"]}; FS = DT["frames"]
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.nan_to_num(np.array([e8.get(kk, np.nan) for kk in key]), nan=0.0); top = rel >= .98
c8 = np.array([np.mean(R_[kk]["conf"]) for kk in key]); t8 = np.array([np.mean(R_[kk]["touch"]) for kk in key]); ntop = np.array([R_[kk]["ntop"] for kk in key])
print("repro corr s8 vs recomputed", round(float(np.corrcoef(s8, c8)[0, 1]), 4))
G = 1337; Sf = lambda P_, F1: F1 * (P_ + G) / 2
ld = lambda f, a="add": {tuple(x[:2]) for x in json.load(open(f, encoding="utf-8"))[a]}
pools["gsw"] = (np.array([kk in ld("ed_gsw.json") for kk in key]), 27.5)
pools["gin"] = (np.array([kk in ld("ed_gin.json", "del") for kk in key]), 38.6)
pools["gwr"] = (np.array([kk in ld("ed_gwr.json", "del") for kk in key]), 39.2)
gswf = L("gsw"); cur = P(lambda k, i: H(gswf, k, i))
frac = t8 / np.maximum(c8, 1e-9)  # share of detector support from boxes touching the frame-top pixels
print("frames p99.9: pct", np.percentile([f["fmax"] for f in FS.values()], [0, 25, 50, 75, 100]).round(1), "| frac fmax>=254", np.mean([f["fmax"] >= 254 for f in FS.values()]).round(2), "| hot pixel share pct", np.percentile([f["frac_hot"] for f in FS.values()], [10, 50, 90]).round(4))
hs = cur & top & (c8 >= .15)
print("cur colour hot", cur.sum(), "| with c8>=.15", hs.sum(), "| none of the boxes touch:", int((hs & (t8 == 0)).sum()), "| touch share <.5:", int((hs & (frac < .5)).sum()))
print("ntop among cur top: pct", np.percentile(ntop[cur & top], [5, 10, 25, 50]).round(0), "| ntop<=2:", int((cur & top & (ntop <= 2)).sum()), "ntop<=5:", int((cur & top & (ntop <= 5)).sum()))
print(f"{'pool':6s} {'cond':>5s} {'ntop':>5s} {'c8>=.15':>7s} {'notouch':>7s} {'nt|c8':>6s} {'ntop<=2':>7s}")
for n in names + ["gsw", "gin", "gwr"]:
    m, p = pools[n]; t = m & top
    if t.sum() < 20: continue
    cond = p / top[m].mean() if n not in ("gin", "gwr", "gsw") else p
    hsp = t & (c8 >= .15)
    print(f"{n:6s} {cond:5.1f} {t.sum():5d} {hsp.sum():7d} {int((hsp & (t8 == 0)).sum()):7d} {((hsp & (t8 == 0)).sum() / max(hsp.sum(), 1)):6.2f} {np.mean(ntop[t] <= 2):7.2f}")
