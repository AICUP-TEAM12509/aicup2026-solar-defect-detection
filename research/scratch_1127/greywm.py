"""Grey IR whole-module brightness per frame: robust z of module mean vs other modules in the frame."""
import json
from pathlib import Path
import numpy as np, cv2
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
gw = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gw.json").read_text(encoding="utf-8"))
cols = set(json.load(open("palz.json", encoding="utf-8")))
rows = []
for k, v in gw.items():
    if "/IR/" not in k or k in cols: continue
    g = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    means, p95s, areas = [], [], []
    for o in v:
        m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [np.round(np.asarray(o["points"])).astype(np.int32)], 1)
        e = cv2.erode(m, np.ones((3, 3), np.uint8)); e = e if e.sum() > 20 else m
        px = g[e.astype(bool)]
        means.append(px.mean()); p95s.append(np.percentile(px, 95)); areas.append(m.sum())
    means = np.array(means); med = np.median(means); mad = np.median(np.abs(means - med)) * 1.4826 + 1.0
    z = (means - med) / mad
    for i, o in enumerate(v):
        rows.append(dict(k=k, i=i, hot=o["label"] == "hotspot", z=float(z[i]), mean=float(means[i]), p95=float(p95s[i]), area=int(areas[i]), n=len(v),
                         rank=int((z > z[i]).sum())))
json.dump(rows, open("greywm.json", "w"))
r = rows; hot = [x for x in r if x["hot"]]
print("grey modules", len(r), "a15 grey hot", len(hot), "frames", len({x["k"] for x in r}))
z = np.array([x["z"] for x in r]); hz = np.array([x["z"] for x in hot])
for t in [2, 3, 4, 6, 8]:
    print("z>=", t, (z >= t).sum(), "of which hot", (hz >= t).sum())
top1 = [x for x in r if x["rank"] == 0 and not x["hot"] and x["n"] >= 4]
print("top1 non-hot per frame (n>=4)", len(top1), "z pct", np.percentile([x["z"] for x in top1], [10, 50, 90]).round(1))
