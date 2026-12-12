import json, numpy as np, collections
z = np.load("crn_IR.npz"); P, G, grp, fr = z["P"], z["G"], z["grp"], z["frame"]
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
md = {i: d[i]["metadata"] for i in set(fr.tolist())}
print("meta keys", list(md[fr[0]].keys())[:20])
e = P - G; c = e.mean(1)
for g in sorted(set(grp)):
    s = grp == g; fs = sorted(set(fr[s].tolist()))
    sz = collections.Counter(str((md[f].get("width"), md[f].get("height"))) for f in fs)
    print(g, s.sum(), "centroid", c[s].mean(0).round(2), "corner", e[s].mean(0).round(2).ravel().tolist(), "std", c[s].std(0).round(2), dict(sz))
