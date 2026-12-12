import json, numpy as np, collections
exec(open("poolcmp.py", encoding="utf-8").read().split("prec = ")[0])
prec = [3.5, 10, 17, 21.5, 29, 32, 33, 42]
fr = collections.defaultdict(list)
for j, r in enumerate(ok): fr[r["k"]].append(j)
med = np.array([r["med"] for r in ok], float); pk = np.array([r["pk"] for r in ok], float); p90 = np.array([r["p90"] for r in ok], float)
feats = {}
iqr = np.zeros(len(ok)); fm = np.zeros(len(ok)); fsd = np.zeros(len(ok))
for k, js in fr.items():
    m = med[js]; q1, q2, q3 = np.percentile(m, [25, 50, 75]); iqr[js] = max(q3 - q1, 1); fm[js] = q2; fsd[js] = max(np.std(m), 1)
feats["R=(pk-med)/iqr"] = (pk - med) / iqr
feats["R2=(p90-med)/iqr"] = (p90 - med) / iqr
feats["(pk-fm)/iqr"] = (pk - fm) / iqr
feats["frameM"] = fm
feats["frameIQR"] = iqr
feats["(med-fm)/iqr"] = (med - fm) / iqr
feats["255-fm"] = 255 - fm
for n, v in feats.items():
    means = [np.nanmedian(v[m]) for m in pools.values()]
    rho = np.corrcoef(np.argsort(np.argsort(means[:8])), np.argsort(np.argsort(prec)))[0, 1]
    print(f"{n:18s} rho {rho:+.2f} |", " ".join(f"{m:7.2f}" for m in means))
print("cols:", list(pools))
# top-81 style positives: a15 with m4>=.5
top = a15h & (m4 >= .5)
for n, v in feats.items(): print(n, "top", round(float(np.nanmedian(v[top])), 2), "n", int(top.sum()))
