"""WP57 (GPT round 11) external check on PV-HSD sequence-held-out val: deletion pool among gdc-like detector hotspots.
A = (old >= .15 & top) | rule  (rule = top & drop >= 30, independent shape evidence, never deleted)
D(tau) = old >= .15 & top & ~rule & agc < tau & cam < tau.   Report n, precision of D (want < .15), F1 A -> A minus D."""
import numpy as np
def f1(p, y): tp = (p & y).sum(); return 2 * tp / max(2 * tp + (p & ~y).sum() + (~p & y).sum(), 1)
for fn, R in (("eval55.npz", ("orig", "he", "phe5", "lin")), ("eval56.npz", ("soft", "sharp", "far", "sub"))):
    Z = np.load(fn); y = Z["meta"][:, 2] == 1; seq = Z["seq"]
    for r in R:
        F = Z[f"feat__{r}"]; top = F[:, 0] == 1; rule = top & (np.nan_to_num(F[:, 2], nan=-99) >= 30)
        old, a, c = Z[f"old__{r}"], Z[f"agc__{r}"], Z[f"cam__{r}"]; det = (old >= .15) & top; A = det | rule
        out = [f"A n {A.sum()} P {y[A].mean():.2f} F1 {f1(A, y):.3f} | det-only {(det & ~rule).sum()} P {y[det & ~rule].mean():.2f}"]
        for tau in (.01, .03, .05, .10, .15):
            D = det & ~rule & (a < tau) & (c < tau)
            out.append(f"t{tau:.2f}: {D.sum()}/{y[D].mean() if D.sum() else 0:.2f} dF1 {f1(A & ~D, y) - f1(A, y):+.4f} seqs {len(np.unique(seq[D]))}")
        print(f"[{r:5s}] " + " | ".join(out))
