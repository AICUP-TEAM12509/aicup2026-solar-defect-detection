import json, sys, collections
from pathlib import Path
import numpy as np, cv2
exec(open("poolcmp.py", encoding="utf-8").read().split("prec = ")[0])
fr = collections.defaultdict(list)
for j, r in enumerate(ok): fr[r["k"]].append(j)
med = np.array([r["med"] for r in ok], float)
rk = np.zeros(len(ok))
for k, js in fr.items():
    o = np.argsort(np.argsort(med[js])); rk[js] = (o + .5) / len(js)
# precision proxy: share of each pool by brightness quintile
for p, m in pools.items(): print(f"{p:9s}", np.histogram(rk[m], bins=5, range=(0, 1))[0] / max(m.sum(), 1))
print("top81-like", np.histogram(rk[a15h & (m4 >= .5)], bins=5, range=(0, 1))[0] / (a15h & (m4 >= .5)).sum())
cold = (~q) & (rk <= .03)
print("coldest 3% non-hot", cold.sum(), "in x1/x2", int((cold & P(lambda k, i: H(x1, k, i) or H(x2, k, i))).sum()))
json.dump([[ok[j]["k"], ok[j]["i"]] for j in np.nonzero(cold)[0]], open("cold3.json", "w"))
np.save("rk.npy", rk)
