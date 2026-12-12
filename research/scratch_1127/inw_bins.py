"""Composition of g8pw colour hotspots by s8 bin x edge, and which LB pools each cell overlaps."""
exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.nan_to_num(np.array([e8.get(kk, np.nan) for kk in key]), nan=0.0); top = rel >= .98; edge = np.nan_to_num(sx, nan=0) >= .75
gsw_ = {tuple(a[:2]) for a in json.load(open("ed_gsw.json", encoding="utf-8"))["add"]}
pools["gsw"] = (np.array([kk in gsw_ for kk in key]), 27.5)
cur = inw | pools["gsw"][0]  # gsw = new base
B = [(0, .05), (.05, .15), (.15, .25), (.25, .4), (.4, 9)]
for a, b in B:
    for e in (False, True):
        c = cur & (s8 >= a) & (s8 < b) & (edge == e)
        ov = {n: int((c & pools[n][0]).sum()) for n in pools if (c & pools[n][0]).sum()}
        print(f"s8 [{a},{b}) {'E' if e else 'I'}: {c.sum():4d}  pools {ov}")
print("cur colour hot", cur.sum(), "top", (cur & top).sum())
