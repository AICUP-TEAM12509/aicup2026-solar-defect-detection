"""Label-free edge-alignment check.  For each quad side, sample the grey profile along the outward normal (d in -4..4 px,
averaged along the middle 70% of the side).  Template per (side, size bin) = mean z-scored profile at TRAIN GT sides.
Estimated outward offset of a side = -argmax_s corr(p(d+s), T(d)).  Step 1: validate on train (pred sides vs true offset).
Step 2: test: compare gsw vs gce (CNN-refined) sides per size bin."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, cv2, shapely.wkb
from shapely.geometry import Polygon
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src"))
from aicup_solar.official_scoring import class_image
from aicup_solar.official_data import polygon
from crn_data import order
D = np.arange(-4, 4.001, .25); T_ = np.linspace(.15, .85, 16); SH = np.arange(-2, 2.001, .125); C = (D >= -2.5) & (D <= 2.5)
BINS = [0, 40, 80, 160, 1e9]


def sbin(q): return int(np.searchsorted(BINS, np.sqrt(abs(Polygon(q).area)), side="right") - 1)


def profiles(grey, Q):
    """Q: (n,4,2) ordered quads -> (n,4,len(D)) profiles and (n,4,2) outward normals."""
    a = Q; b = np.roll(Q, -1, axis=1); u = b - a; u /= np.linalg.norm(u, axis=2, keepdims=True) + 1e-9
    nrm = np.stack([u[..., 1], -u[..., 0]], -1)
    pts = a[:, :, None, None, :] + T_[None, None, :, None, None] * (b - a)[:, :, None, None, :] + D[None, None, None, :, None] * nrm[:, :, None, None, :]
    mx = pts[..., 0].astype(np.float32).reshape(-1, len(D)); my = pts[..., 1].astype(np.float32).reshape(-1, len(D))
    v = cv2.remap(grey, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(Q), 4, len(T_), len(D))
    return v.mean(2), nrm


def z(p): return (p - p.mean(-1, keepdims=True)) / (p.std(-1, keepdims=True) + 1e-6)


def est(p, T):
    """p (n,len(D)), T (len(D)) -> outward offset estimate per row."""
    best = np.full(len(p), -9.); arg = np.zeros(len(p))
    for s in SH:
        ps = np.stack([np.interp(D[C] + s, D, r) for r in p]); c = (z(ps) * z(T[C])[None]).mean(1)
        m = c > best; best[m] = c[m]; arg[m] = s
    return -arg, best


# ---------- train ----------
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
O = lambda p: type("O", (), {"polygon": p})()
TG, TP, TB, TRUE = [], [], [], []
for fi, s in enumerate(d):
    if s["metadata"]["modality"] != "EO" or fi % 2: continue
    shp = json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"]
    gt = [(polygon(x["points"]), np.array(x["points"], float)) for x in shp]
    pr = [shapely.wkb.loads(bytes.fromhex(o["wkb"])) for o in s["instances"]]
    if not gt or not pr: continue
    r = class_image([O(g[0]) for g in gt], [O(p) for p in pr])
    Gs, Ps = [], []
    for i, j in r["matches"]:
        gp = gt[i][1]; pp = np.array(pr[j].exterior.coords)[:-1]
        if len(gp) != 4 or len(pp) != 4: continue
        P = order(pp); G = min((np.roll(order(gp), k, 0) for k in range(4)), key=lambda x: np.abs(x - P).max()); Gs.append(G); Ps.append(P)
    if not Ps: continue
    grey = cv2.cvtColor(cv2.imdecode(np.fromfile(s["images"]["image"]["uri"].split(":", 1)[1], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY).astype(np.float32)
    Gs, Ps = np.array(Gs), np.array(Ps)
    pg, ng = profiles(grey, Gs); pp_, _ = profiles(grey, Ps)
    e = Ps - Gs; mid = (e + np.roll(e, -1, axis=1)) / 2; TRUE.append((mid * ng).sum(-1))
    TG.append(pg); TP.append(pp_); TB.append([sbin(q) for q in Gs])
TG, TP, TB, TRUE = np.concatenate(TG), np.concatenate(TP), np.concatenate(TB), np.concatenate(TRUE)
TPL = {(j, b): z(TG[TB == b, j]).mean(0) for j in range(4) for b in range(len(BINS) - 1) if (TB == b).sum() > 100}
fb = {j: z(TG[:, j]).mean(0) for j in range(4)}
print("train sides", TG.shape, "bins", np.bincount(TB))
for b in range(len(BINS) - 1):
    for j in range(4):
        s = TB == b
        if s.sum() < 100: continue
        T = TPL[(j, b)]; eg, _ = est(TG[s, j], T); ep, cp = est(TP[s, j], T)
        print(f"bin {BINS[b]}-{BINS[b+1]} side {'TRBL'[j]} n={s.sum()} | est@GT mean {eg.mean():+.2f} | true off mean {TRUE[s, j].mean():+.2f}"
              f" est@pred mean {ep.mean():+.2f} corr {np.corrcoef(ep, TRUE[s, j])[0, 1]:.2f}")
np.save("edge_tpl.npy", np.array([[TPL.get((j, b), fb[j]) for b in range(len(BINS) - 1)] for j in range(4)]))
# ---------- test ----------
IMG = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
S = R / "submissions"; A = json.load(open(S / "gsw.json", encoding="utf-8")); B = json.load(open(S / "gce.json", encoding="utf-8"))
res = {b: {"gsw": [], "gce": []} for b in range(len(BINS) - 1)}
for k in A:
    if "/EO/" not in k: continue
    grey = cv2.cvtColor(cv2.imdecode(np.fromfile(str(IMG / k), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY).astype(np.float32)
    qa = np.array([order(np.array(o["points"], float)) for o in A[k]]); qb = np.array([order(np.array(o["points"], float)) for o in B[k]])
    pa, _ = profiles(grey, qa); pb, _ = profiles(grey, qb); bs = np.array([sbin(q) for q in qa])
    for b in set(bs.tolist()):
        m = bs == b
        res[b]["gsw"].append(np.stack([est(pa[m, j], TPL.get((j, b), fb[j]))[0] for j in range(4)], 1))
        res[b]["gce"].append(np.stack([est(pb[m, j], TPL.get((j, b), fb[j]))[0] for j in range(4)], 1))
for b in res:
    if not res[b]["gsw"]: continue
    ga, gb = np.concatenate(res[b]["gsw"]), np.concatenate(res[b]["gce"])
    print(f"TEST bin {BINS[b]}-{BINS[b+1]} n={len(ga)} | est outward offset T/R/B/L  gsw", ga.mean(0).round(2), "gce", gb.mean(0).round(2),
          "| mean |est| gsw", np.abs(ga).mean().round(3), "gce", np.abs(gb).mean().round(3))
