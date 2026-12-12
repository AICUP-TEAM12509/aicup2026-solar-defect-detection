import numpy as np
Z = np.load("eval56.npz"); W = np.load("wp59_pv.npy"); y = Z["meta"][:, 2] == 1
F = Z["feat__he"]; top = F[:, 0] == 1; drop = np.nan_to_num(F[:, 2], nan=-99); old = Z["old__he"]; v = np.nan_to_num(W[:, 3], nan=99)
A = top & ((old >= .15) | (drop >= 30))
for q in (1.05, 1.20, 1.52):
    for nm, m in (("old<.15 & drop>=30 (rule adds)", A & (old < .15) & (drop >= 30)), ("old<.15 all A", A & (old < .15))):
        lo = m & (v < q); print(f"PV q {q:.2f} {nm:30s} low n {lo.sum():4d} prec {y[lo].mean():.3f} | rest prec {y[m & ~lo].mean():.3f} (n {(m & ~lo).sum()})")
