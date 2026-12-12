"""Deletion list: gsw colour hotspots whose peak is interior (sx<.75, sx known) and s8 (m6_800) < .25."""
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.nan_to_num(np.array([e8.get(kk, np.nan) for kk in key]), nan=0.0)
gswf = L("gsw"); cur = P(lambda k, i: H(gswf, k, i))
known = ~np.isnan(sx); intr = known & (sx < .75)
print("cur colour hot", cur.sum(), "| sx NaN among cur", int((cur & ~known).sum()), "| s8 NaN among cur", int(sum(1 for kk, c in zip(key, cur) if c and kk not in e8)))
sel = cur & intr & (s8 < .25)
print("interior s8<.25:", sel.sum(), "| <.15:", (sel & (s8 < .15)).sum(), "| .15-.25:", (sel & (s8 >= .15)).sum())
print("sx pct among sel", np.percentile(sx[sel], [0, 25, 50, 75, 100]).round(3), "| s8 pct", np.percentile(s8[sel], [0, 25, 50, 75, 100]).round(3))
fr = {}
for kk, s in zip(key, sel):
    if s: fr.setdefault(kk[0], []).append(kk[1])
# within a frame, list the most-confident (highest s8) first so the TEXT guard keeps the best one
sc = {kk: v for kk, v in zip(key, s8)}
dl = [[k, i] for k, ii in fr.items() for i in sorted(ii, key=lambda i: -sc[(k, i)])]
nh = {k: sum(o["label"] == "hotspot" for o in gswf[k]) for k in fr}
print("frames", len(fr), "| frames that would lose all hotspots", sum(1 for k in fr if nh[k] == len(fr[k])))
json.dump({"del": dl}, open("ed_gin.json", "w", encoding="utf-8"))
