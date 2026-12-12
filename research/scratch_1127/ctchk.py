import json, numpy as np
T = json.load(open("trtop2.json"))
top = [r for r in T if r["rel"] >= .98]; hf = [r for r in top if r["anyhot"]]; nf = [r for r in top if not r["anyhot"]]
print("TRAIN top modules in hot frames:", len(hf), "| in no-hot frames:", len(nf))
for t in (.1, .15, .2, .25, .3):
    a = [r for r in hf if r["ct"] >= t]; h = sum(r["hot"] for r in a)
    print(f"  ct>={t}: hot-frames n {len(a):4d} prec {h / max(len(a), 1):.2f} recall {h / sum(r['hot'] for r in hf):.2f} | no-hot frames n {sum(r['ct'] >= t for r in nf)}")
print("  per group hot ct pct:", {g: np.percentile([r["ct"] for r in hf if r["hot"] and r["g"] == g], [5, 50]).round(2).tolist() for g in ("G01", "G02", "G03", "G04")})
# TEST colour: ct = (max - median)/fmax on the palette index
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
F2 = {(q["k"], q["i"]): q for q in F}
fm = {}
for r in json.load(open("topx.json")): fm[(r["k"], r["i"])] = r["mx"] / max(r["rel"], 1e-6)
ctn = np.array([(F2[kk]["pk"] - F2[kk]["med"]) / fm[kk] for kk in key])
top = rel >= .98
print("\nTEST pools (top members): cond precision vs ct")
cp, mc = [], []
for n in names:
    m, p = pools[n]; t = m & top
    if not t.any(): continue
    c = p / top[m].mean(); cp.append(c); mc.append(np.median(ctn[t]))
    print(f"  {n:6s} cond {c:5.1f}% n {t.sum():4d} | ct med {np.median(ctn[t]):.3f} | ct>=.15 {np.mean(ctn[t] >= .15):.2f} ct>=.2 {np.mean(ctn[t] >= .2):.2f} ct>=.3 {np.mean(ctn[t] >= .3):.2f}")
rk = lambda a: np.argsort(np.argsort(a))
print("  spearman(cond prec, ct med) =", round(float(np.corrcoef(rk(cp), rk(mc))[0, 1]), 2))
for nm_, m in (("g8pw hot", inw & top), ("non-hot top", ~inw & top)):
    print(f"  {nm_:12s} n {m.sum():5d} ct pct {np.percentile(ctn[m], [10, 25, 50, 75, 90]).round(3)} | ct>=.2 {int((m & (ctn >= .2)).sum())} ct>=.3 {int((m & (ctn >= .3)).sum())} ct>=.4 {int((m & (ctn >= .4)).sum())} | ct<.1 {int((m & (ctn < .1)).sum())}")
np.save("ctn.npy", ctn)
