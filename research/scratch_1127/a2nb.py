exec(open("a2add.py", encoding="utf-8").read().split("cand = top & ~cur")[0])
from shapely.geometry import Polygon
cand = top & ~cur
gsw = L("gsw"); PG = {}
def poly(k, i):
    if (k, i) not in PG: PG[(k, i)] = Polygon(gsw[k][i]["points"]).buffer(0)
    return PG[(k, i)]
hotset = {}
for kk, c in zip(key, cur):
    if c: hotset.setdefault(kk[0], []).append(kk[1])
def nbhot(kk):
    p = poly(*kk)
    return any(poly(kk[0], j).distance(p) < 4 for j in hotset.get(kk[0], []) if j != kk[1])
gxt = ld("ed_gxt.json"); gx = np.array([kk in gxt for kk in key])
for nm, sel in [("cand all", cand), ("cand drop>=30", cand & (drop >= 30)), ("cand drop>=30 not gxt", cand & (drop >= 30) & ~gx), ("gxt", gx), ("cur hi-s8", cur & top & (s8 >= .15))]:
    idx = np.nonzero(sel)[0]
    sub = idx if len(idx) <= 800 else np.random.default_rng(0).choice(idx, 800, replace=False)
    nb = np.mean([nbhot(key[j]) for j in sub]); edge = np.nanmean(sx[sel] >= .75)
    print(f"{nm:22s} n={sel.sum():5d} | next to a current hotspot {nb:.2f} | peak at edge (sx>=.75) {edge:.2f} | core px median {np.nanmedian(feat['core'][sel]):.0f} | s8 median {np.median(s8[sel]):.3f}")
