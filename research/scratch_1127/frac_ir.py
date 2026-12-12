import json, numpy as np, shapely.wkb
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
oof = [np.array(shapely.wkb.loads(bytes.fromhex(o["wkb"])).exterior.coords)[:-1] for s in d if s["metadata"]["modality"] == "IR" for o in s["instances"]]
g = json.load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gsw.json", encoding="utf-8"))
cols = set(json.load(open("palz.json", encoding="utf-8")))
def fp(nm, Q):
    Q = [q for q in Q if len(q) == 4]; c = np.concatenate(Q); f = np.mod(c, 1)
    s = np.array([np.sqrt(abs(np.cross(q[2] - q[0], q[3] - q[1])) / 2) for q in Q])
    print(nm, len(Q), "x.5", np.isclose(f, .5, atol=1e-6).mean(0).round(3), "x.25/.75", (np.isclose(f, .25, atol=1e-6) | np.isclose(f, .75, atol=1e-6)).mean(0).round(3), "side pct", np.percentile(s, [10, 50, 90]).round(1))
fp("oof IR", oof)
fp("test IR grey", [np.array(o["points"], float) for k, v in g.items() if "/IR/" in k and k not in cols for o in v])
fp("test IR colour", [np.array(o["points"], float) for k, v in g.items() if "/IR/" in k and k in cols for o in v])
