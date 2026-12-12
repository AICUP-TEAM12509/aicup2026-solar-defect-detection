"""PV-HSD val (masked, our module split): does frame context change precision of low-score modules?"""
import numpy as np
d = np.load("D:/aicup-solar/runs/wp27/pvhsd-val-modules.npz")
img, lab, z = d["img"], d["label"], d["z"]; s = (d["y11s"] + d["y26m"]) / 2
print("modules", len(img), "frames", len(set(img)), "pos", lab.sum(), "frames with pos", len(set(img[lab])))
hi = {}; nhi = {}
for t in (.5,):
    for i in set(img): m = img == i; nhi[i] = int((s[m] >= t).sum())
nh = np.array([nhi[i] for i in img])
for lo, hi_ in ((.05, .1), (.1, .2), (.2, .3), (.3, .5)):
    b = (s >= lo) & (s < hi_)
    row = []
    for name, c in (("frame nhi=0", nh == 0), ("nhi=1", nh == 1), ("nhi 2-3", (nh >= 2) & (nh <= 3)), ("nhi>=4", nh >= 4)):
        m = b & c; row.append(f"{name}: {m.sum():4d} p {lab[m].mean() if m.sum() else float('nan'):.2f}")
    print(f"score [{lo},{hi_}) all {b.sum():4d} p {lab[b].mean():.2f} | " + " | ".join(row))
# within-frame rank: low-score module that is the frame's top-ranked vs not
print("--- z interplay in [.1,.3):")
b = (s >= .1) & (s < .3)
for zl, zh in ((-9, 2), (2, 4), (4, 6), (6, 99)):
    m = b & (z >= zl) & (z < zh); print(f"z [{zl},{zh}) n {m.sum()} p {lab[m].mean() if m.sum() else float('nan'):.2f}")
