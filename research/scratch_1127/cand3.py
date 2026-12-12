exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.nan_to_num(np.array([e8.get(kk, np.nan) for kk in key]), nan=0.0); top = rel >= .98; edge = np.nan_to_num(sx, nan=0) >= .75
gswf = L("gsw"); cur = P(lambda k, i: H(gswf, k, i))
xt = np.array([kk in {tuple(x[:2]) for x in json.load(open("ed_x1t.json", encoding="utf-8"))["add"]} for kk in key])
for a, b in ((.25, 9), (.2, .25), (.15, .2), (.12, .15), (.10, .12), (.08, .10)):
    c = top & ~cur & (s8 >= a) & (s8 < b)
    ov = {n: int((c & pools[n][0]).sum()) for n in pools if (c & pools[n][0]).sum()}
    print(f"non-hot top s8 [{a},{b}): {c.sum():4d} edge {int((c & edge).sum())} x1t {int((c & xt).sum())} pools {ov}")
print("non-hot below-top s8>=.15:", int((~top & ~cur & (s8 >= .15)).sum()))
