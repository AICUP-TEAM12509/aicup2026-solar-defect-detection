"""IR matched OOF quads: signed outward offset of each predicted side vs GT side, split into outer sides (black beyond)
and internal sides (another module beyond), by colour/grey frame and group."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
z = np.load("crn_IR.npz"); P, G, fr, grp = z["P"].astype(float), z["G"].astype(float), z["frame"], z["grp"]
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
rows = []
for f in sorted(set(fr.tolist())):
    idx = np.where(fr == f)[0]
    bgr = cv2.imdecode(np.fromfile(d[f]["images"]["image"]["uri"].split(":", 1)[1], np.uint8), cv2.IMREAD_COLOR)
    fg = (bgr.max(2) > 10).astype(np.float32); colour = float(np.abs(bgr[..., 0].astype(int) - bgr[..., 2]).mean() > 3)
    for i in idx:
        a = G[i]; b = np.roll(G[i], -1, 0); u = b - a; L = np.linalg.norm(u, axis=1); u /= L[:, None]; n = np.stack([u[:, 1], -u[:, 0]], 1)
        # outward normal check: polygon ordered clockwise on screen -> (uy,-ux) points outward; verify with centroid
        c = G[i].mean(0); mid = (a + b) / 2
        sgn = np.sign(((mid - c) * n).sum(1)); n *= sgn[:, None]
        e = P[i] - G[i]; em = (e + np.roll(e, -1, 0)) / 2; off = (em * n).sum(1)
        for k in range(4):
            ts = np.linspace(.25, .75, 7); pts = a[k] + ts[:, None] * (b[k] - a[k]) + 2.5 * n[k]
            v = cv2.remap(fg, pts[:, 0].astype(np.float32)[None], pts[:, 1].astype(np.float32)[None], cv2.INTER_NEAREST, borderValue=0)[0]
            rows.append((off[k], float(v.mean() < .3), colour, grp[i], k, L.min()))
R = np.array([r[:3] + (r[4], r[5]) for r in rows], float); g = np.array([r[3] for r in rows])
for name, m in (("outer", R[:, 1] == 1), ("internal", R[:, 1] == 0)):
    for cn, cm in (("grey", R[:, 2] == 0), ("colour", R[:, 2] == 1)):
        s = m & cm
        print(f"{name:8s} {cn:6s} n {s.sum():6d} mean off {R[s,0].mean():+.3f} |off| {np.abs(R[s,0]).mean():.3f} rms {np.sqrt((R[s,0]**2).mean()):.3f} | by side T/R/B/L", [round(R[s & (R[:,3]==k), 0].mean(), 2) for k in range(4)])
print("share of squared side error: outer", (R[R[:,1]==1,0]**2).sum() / (R[:,0]**2).sum())
for gg in sorted(set(g)):
    s = g == gg
    print(gg, "outer mean", R[s & (R[:,1]==1), 0].mean().round(3), "internal mean", R[s & (R[:,1]==0), 0].mean().round(3), "internal |off|", np.abs(R[s & (R[:,1]==0), 0]).mean().round(3), "n", s.sum() // 4)
