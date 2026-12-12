exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]; e8 = {eidx[j]: float(z["m6_800"][j]) for j in range(len(eidx))}
s8 = np.array([e8.get(kk, np.nan) for kk in key]); top = rel >= .98; edge = np.nan_to_num(sx, nan=0) >= .75
x1t = {tuple(a[:2]) for a in json.load(open("ed_x1t.json", encoding="utf-8"))["add"]}; gsw = {tuple(a[:2]) for a in json.load(open("ed_gsw.json", encoding="utf-8"))["add"]}
used = np.array([kk in x1t or kk in gsw for kk in key])
for n in names:
    m = pools[n][0] & top; print(f"{n:6s} s8 med {np.nanmedian(s8[m]):.3f} | edge {edge[m].mean():.2f}")
for lo_, hi_ in ((.05, .08), (.08, .10), (.10, .12), (.12, .15)):
    c = top & ~inw & ~used & (s8 >= lo_) & (s8 < hi_)
    print(f"s8 [{lo_},{hi_}) top non-hot unused: {c.sum():4d} | edge {int((c & edge).sum())} | in x2 {int((c & pools['x2'][0]).sum())} x1 {int((c & pools['x1'][0]).sum())} gsR {int((c & pools['gsR'][0]).sum())}")
