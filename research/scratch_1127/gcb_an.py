import json, numpy as np, collections
from shapely.geometry import Polygon
S = r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions"
a = json.load(open(S + r"\gsw.json", encoding="utf-8")); b = json.load(open(S + r"\gcb.json", encoding="utf-8"))
BINS = [0, 25, 40, 80, 160, 1e9]; st = collections.defaultdict(list); fr = collections.defaultdict(set)
for k in a:
    if "/EO/" not in k: continue
    for o, o2 in zip(a[k], b[k]):
        p, p2 = Polygon(o["points"]), Polygon(o2["points"]); s = np.sqrt(p.area); bi = int(np.searchsorted(BINS, s, side="right") - 1)
        iou = p.intersection(p2).area / p.union(p2).area
        st[(o["label"], bi)].append(1 - iou); fr[(o["label"], bi)].add(k)
for key in sorted(st):
    v = np.array(st[key]); print(key[0], f"{BINS[key[1]]}-{BINS[key[1]+1]}", "n", len(v), "frames", len(fr[key]), "mean 1-IoU(gsw,gcb)", v.mean().round(4))
