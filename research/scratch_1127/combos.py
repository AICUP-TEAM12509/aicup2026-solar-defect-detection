import itertools, sys, json
import numpy as np
from sklearn.metrics import average_precision_score
d = np.load(sys.argv[1])
names = [n for n in ("y11s", "m11", "y26m", "m26", "m11m") if n in d.files]
ok = ~d["small"]; y = d["label"][ok]; z = d["z"][ok]
res = []
for k in range(1, len(names) + 1):
    for c in itertools.combinations(names, k):
        s = np.mean([d[n][ok] for n in c], 0)
        ap = average_precision_score(y, s)
        add = (z < 6)
        bands = {}
        for t in (.15, .2, .25, .3):
            m = add & (s >= t)
            bands[t] = (int(m.sum()), round(float(y[m].mean()), 3) if m.sum() else None)
        res.append((round(ap, 4), "+".join(c), bands))
for r in sorted(res, reverse=True)[:12]:
    print(r)
print("singles:", [r for r in res if "+" not in r[1]])
