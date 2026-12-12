"""Colour IR view links (WP49 link on luminance): per link, correlation of matched modules' blob z (palz zl).
Correct links should give high z agreement; one-module grid shifts give ~0. Also: label agreement of a15 hotspots."""
import json, sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp49_crack_views import link, project, module_at, read_grey, TEST
S = Path(__file__).parent
pz = json.load(open(S / "palz.json"))
a15 = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json").read_text(encoding="utf-8"))
keys = sorted(pz)
polys = {k: [Polygon(o["points"]).buffer(0) for o in a15[k]] for k in keys}
links = link({k: read_grey(TEST / k) for k in keys})
print("colour links", len(links), "frames", len({a for a, _, _ in links}))
out = []
for ka, kb, H in links:
    za, zb, ha, hb = [], [], [], []
    for i, pp in enumerate(polys[ka]):
        q = project(H, np.asarray(pp.centroid.coords[0]))
        j = module_at(polys[kb], q) if (0 <= q[0] < 640 and 0 <= q[1] < 512) else None
        if j is None: continue
        za.append(pz[ka]["zl"][i]); zb.append(pz[kb]["zl"][j]); ha.append(pz[ka]["lab"][i] == "hotspot"); hb.append(pz[kb]["lab"][j] == "hotspot")
    if len(za) < 8: continue
    za, zb = np.array(za), np.array(zb)
    r = float(np.corrcoef(np.argsort(np.argsort(za)), np.argsort(np.argsort(zb)))[0, 1])
    ha, hb = np.array(ha), np.array(hb)
    strong = za >= 6
    out.append(dict(a=ka, b=kb, n=len(za), r=r, hot_agree=float((ha & hb).sum() / max((ha | hb).sum(), 1)),
                    strong=int(strong.sum()), strong_hit=int((strong & (zb >= 4)).sum())))
json.dump(out, open(S / "collink.json", "w"))
r = np.array([o["r"] for o in out])
print("links scored", len(out), "rank-corr pct", np.percentile(r, [10, 25, 50, 75, 90]).round(2))
for lo, hi in [(-1, .2), (.2, .5), (.5, 1.01)]:
    s = [o for o in out if lo <= o["r"] < hi]
    if s: print(f"r[{lo},{hi}) links {len(s)} hot jaccard {np.mean([o['hot_agree'] for o in s]):.2f} strong z>=6 seen again(z>=4) {sum(o['strong_hit'] for o in s)}/{sum(o['strong'] for o in s)}")
