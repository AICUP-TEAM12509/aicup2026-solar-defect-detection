"""Compare post-processing fingerprints of OOF EO quads vs gsw test EO quads: fraction of coords at exact .5 / .0,
quad side-length stats, angle stats.  Same fingerprint => same geometry pipeline => same systematic bias."""
import json, numpy as np, shapely.wkb
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
oof = [np.array(shapely.wkb.loads(bytes.fromhex(o["wkb"])).exterior.coords)[:-1] for s in d if s["metadata"]["modality"] == "EO" for o in s["instances"]]
g = json.load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gsw.json", encoding="utf-8"))
tst = [np.array(o["points"], float) for k, v in g.items() if "/EO/" in k for o in v]
for nm, Q in (("oof", oof), ("test", tst)):
    Q = [q for q in Q if len(q) == 4]; c = np.concatenate(Q); f = np.mod(c, 1)
    half = np.isclose(f, .5, atol=1e-6).mean(0); integ = (np.isclose(f, 0, atol=1e-6) | np.isclose(f, 1, atol=1e-6)).mean(0)
    s = np.array([np.sqrt(abs(np.cross(q[2] - q[0], q[3] - q[1])) / 2) for q in Q])
    print(nm, len(Q), "x.5 frac (x,y)", half.round(3), "int frac", integ.round(3), "side pct", np.percentile(s, [10, 50, 90]).round(1))
