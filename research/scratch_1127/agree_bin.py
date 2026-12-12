import numpy as np
for fn, R in (("eval56.npz", ("he", "soft", "sharp", "far", "sub")), ("eval55.npz", ("phe5", "lin"))):
    Z = np.load(fn); y = Z["meta"][:, 2] == 1
    for r in R:
        F = Z[f"feat__{r}"]; top = F[:, 0] == 1; rule = top & (np.nan_to_num(F[:, 2], nan=-99) >= 30)
        old = Z[f"old__{r}"]; g = ~(((old >= .15) & top) | rule) & top & (old < .15); a, c = Z[f"agc__{r}"], Z[f"cam__{r}"]
        both = g & (a >= .15) & (c >= .15); lo = both & (np.minimum(a, c) < .30); hi = both & (np.minimum(a, c) >= .30)
        ao = g & (a >= .15) & (c < .15); aol = ao & (a < .30)
        f = lambda s: f"{s.sum()}/{y[s].mean() if s.sum() else 0:.2f}"
        print(f"[{r:5s}] agree med {np.median(np.minimum(a, c)[both]):.2f} | agree lo(min<.30) {f(lo)} hi {f(hi)} | agc-only lo(agc<.30) {f(aol)}")
