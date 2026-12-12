"""Post-hoc diagnostic (external PV-HSD val only): gated add pool at fixed tau .15 for agc, cam, agc&cam (agreement), agc|cam."""
import numpy as np
for fn, R in (("eval56.npz", ("he", "soft", "sharp", "far", "sub")), ("eval55.npz", ("he", "phe5", "lin"))):
    Z = np.load(fn); y = Z["meta"][:, 2] == 1
    for r in R:
        F = Z[f"feat__{r}"]; top = F[:, 0] == 1; rule = top & (np.nan_to_num(F[:, 2], nan=-99) >= 30)
        old = Z[f"old__{r}"]; A = ((old >= .15) & top) | rule; g = ~A & top & (old < .15)
        a, c = g & (Z[f"agc__{r}"] >= .15), g & (Z[f"cam__{r}"] >= .15)
        out = []
        for n, s in (("agc", a), ("cam", c), ("and", a & c), ("agc-only", a & ~c), ("or", a | c)):
            out.append(f"{n} {s.sum()}/{y[s].mean() if s.sum() else 0:.2f}")
        print(f"{fn[:6]} [{r:5s}] " + " | ".join(out))
