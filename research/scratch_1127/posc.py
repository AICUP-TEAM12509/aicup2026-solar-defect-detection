"""GPT idea: is the heat source at the SAME physical spot across views (real fault) or does it move/vanish (reflection)?
Per frame: residual R = smooth(I) - median(I, ~module size); per module peak (value, location) and per-frame robust z.
For every view link (fixed wp49 linker) and matched module pair A_i -> B_j: project A's peak location into B and read
B's residual there (7x7 max) as z_at (B-frame scale); also B's own module z and peak distance.
usage: posc.py train|test -> posc_<mode>.json rows {k,i,hot,z,oth:[[kb,j,zat,zb,dist]]}"""
import json, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon, Point
from scipy.spatial import cKDTree
R0 = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R0 / "scripts")); sys.path.insert(0, str(R0 / "src"))
from wp49_crack_views import link, project, read_grey, TRAIN, TEST
mode = sys.argv[1]


from aicup_solar.ir_blob import GRID, BORDER, REPEAT_QUANTILE, MIN_REPEAT_MODULES, BACKGROUND_KERNEL, NOISE_FLOOR, FALLBACK_CENTRE, FALLBACK_SCALE
from aicup_solar.module_cls import module_quad
GW, GH = GRID
INNER = np.zeros((GH, GW), bool); INNER[BORDER:GH - BORDER, BORDER:GW - BORDER] = True


def prep(I, P):
    """ir_blob.module_scores hats (canonical module raster, repeated structure removed) + the perspective map of each
    module, so a peak can be moved to image pixels and an image point can be read back in module coordinates."""
    n = len(P); hats = np.zeros((n, GH, GW), np.float32); Ms = []
    dest = np.array([[0, 0], [GW - 1, 0], [GW - 1, GH - 1], [0, GH - 1]], np.float32)
    for i, p in enumerate(P):
        q = np.asarray(module_quad(p), np.float32)
        if np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]) < np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]):
            q = np.roll(q, 1, axis=0)
        M = cv2.getPerspectiveTransform(q, dest); Ms.append(M)
        long_side = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        crop = cv2.warpPerspective(I, M, (GW, GH), flags=cv2.INTER_AREA if long_side > GW else cv2.INTER_LINEAR)
        bg = cv2.medianBlur(cv2.copyMakeBorder(np.clip(crop, 0, 255).astype(np.uint8), 8, 8, 8, 8, cv2.BORDER_REFLECT), BACKGROUND_KERNEL)[8:-8, 8:-8]
        hats[i] = cv2.GaussianBlur(crop - bg.astype(np.float32), (3, 3), 0)
    if n >= MIN_REPEAT_MODULES:
        hats = np.clip(hats - np.percentile(np.concatenate([hats, hats[:, ::-1, ::-1]]), REPEAT_QUANTILE, axis=0), 0, None)
    hi = np.where(INNER, hats, 0); peaks = hi.reshape(n, -1).max(1)
    if n >= MIN_REPEAT_MODULES:
        c = float(np.median(peaks)); s = 1.4826 * float(np.median(np.abs(peaks - c)))
    else:
        c, s = FALLBACK_CENTRE, FALLBACK_SCALE
    s = max(s, NOISE_FLOOR); loc = []
    for i in range(n):
        v, u = np.unravel_index(np.argmax(hi[i]), hi[i].shape)
        loc.append(cv2.perspectiveTransform(np.float32([[[u, v]]]), np.linalg.inv(Ms[i]))[0, 0])
    C = np.array([p.centroid.coords[0] for p in P])
    pitch = float(np.median(cKDTree(C).query(C, 2)[0][:, 1])) if len(C) > 2 else 50.
    return dict(hats=hats, M=Ms, z=(peaks - c) / s, c=c, s=s, loc=np.array(loc, float), C=C, P=P, pitch=pitch)


def read_at(B, j, pt):
    """B's hat around image point pt in module j's raster (5x5 canonical window, inner area only)."""
    u, v = cv2.perspectiveTransform(np.float32([[pt]]), B["M"][j])[0, 0]
    if not (-2 <= u < GW + 2 and -2 <= v < GH + 2): return float("nan")
    u0, u1 = int(np.clip(round(u) - 2, BORDER, GW - BORDER - 1)), int(np.clip(round(u) + 3, BORDER + 1, GW - BORDER))
    v0, v1 = int(np.clip(round(v) - 2, BORDER, GH - BORDER - 1)), int(np.clip(round(v) + 3, BORDER + 1, GH - BORDER))
    return float((B["hats"][j][v0:v1, u0:u1].max() - B["c"]) / B["s"])


def run_links(F, keys, topk):
    other = defaultdict(list)
    for ka, kb, H in link({k: F[k]["img"] for k in keys}, topk=topk, min_inliers=40):
        A, B = F[ka], F[kb]
        Q = np.array([project(H, c) for c in A["C"]]); d, j = cKDTree(B["C"]).query(Q)
        ok = np.array([dd < .35 * B["pitch"] and B["P"][jj].contains(Point(q)) for q, jj, dd in zip(Q, j, d)])
        if ok.sum() < 5: continue
        for i in np.nonzero(ok)[0]:
            jj = int(j[i]); x, y = A["loc"][i]
            qx, qy = project(H, (x, y))
            zat = read_at(B, jj, (qx, qy))
            bx, by = B["loc"][jj]
            dist = float(np.hypot(qx - bx, qy - by) / B["pitch"]) if np.isfinite(bx) else float("nan")
            other[(ka, int(i))].append([kb, jj, zat, float(B["z"][jj]), dist])
    return other


rows = []
if mode == "train":
    fr = json.load(open("D:/aicup-solar/runs/wp35/comp/frames.json", encoding="utf-8"))
    grp = {Path(f["image"]).stem: f["group"] for f in fr}
    labs = {}
    for f in sorted((TRAIN / "train/IR/label").glob("*.json")):
        sh = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if len(sh) >= 5: labs[f.stem] = sh
    for g in sorted({grp[k] for k in labs}):
        keys = sorted(k for k in labs if grp[k] == g); F = {}
        for k in keys:
            P = [Polygon(s["points"]).buffer(0) for s in labs[k]]; P = [max(p.geoms, key=lambda q: q.area) if p.geom_type == "MultiPolygon" else p for p in P]
            img = read_grey(TRAIN / "train/IR/image" / (k + ".jpg"))
            F[k] = prep(img.astype(np.float32), P); F[k]["img"] = img
        oth = run_links(F, keys, 6)
        for k in keys:
            for i, s in enumerate(labs[k]):
                rows.append(dict(g=g, k=k, i=i, hot=s["label"] == "hotspot", z=float(F[k]["z"][i]), oth=oth.get((k, i), [])))
        print(g, len(keys), "frames", sum(bool(oth.get((k, i))) for k in keys for i in range(len(labs[k]))), "modules linked", flush=True)
else:
    from wp37_warm_module import temperature_index
    curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
    base = json.loads((R0 / "submissions/g8p.json").read_text(encoding="utf-8"))
    keys = sorted(k for k in json.load(open("palz.json", encoding="utf-8")) if len(base[k]) >= 5); F = {}
    for k in keys:
        bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
        P = [Polygon(o["points"]).buffer(0) for o in base[k]]; P = [max(p.geoms, key=lambda q: q.area) if p.geom_type == "MultiPolygon" else p for p in P]
        F[k] = prep(temperature_index(bgr, curve).astype(np.float32), P); F[k]["img"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    oth = run_links(F, keys, 8)
    for k in keys:
        for i, o in enumerate(base[k]):
            rows.append(dict(k=k, i=i, hot=o["label"] == "hotspot", z=float(F[k]["z"][i]), oth=oth.get((k, i), [])))
    print("test colour", len(keys), "frames", sum(bool(r["oth"]) for r in rows), "modules linked")
json.dump(rows, open(f"posc_{mode}.json", "w"))
print("rows", len(rows))
