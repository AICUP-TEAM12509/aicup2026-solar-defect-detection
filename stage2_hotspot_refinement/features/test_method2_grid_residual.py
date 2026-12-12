import json
from pathlib import Path
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

GDL0 = Path("D:/aicup/gdl.json")
GDL195 = Path("D:/aicup/gdl_del195.json")
GDL_BEST = Path("D:/aicup/gdl_del195_onlyv8.json")
V8DEL = Path("D:/aicup/gdl_v8_del.json")
V10DEL = Path("D:/aicup/gdl_del195_v10del.json")
V10_P = Path("D:/aicup/test_ir_v10_heatmap_scores.json")
TEST = Path("D:/aicup/9_30_test_set")

# Build exact 256-entry INFERNO BGR LUT for fast linear thermal inversion
lut_bgr = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.float32)

def invert_inferno_cpu(bgr):
    # Downsample to 6-bit RGB or direct chunked L2 distance (fast on 640x512)
    flat = bgr.reshape(-1, 3).astype(np.float32)
    # Chunk to keep RAM low
    out = np.empty(len(flat), dtype=np.uint8)
    for i in range(0, len(flat), 65536):
        c = flat[i : i + 65536]
        d = ((c[:, None, :] - lut_bgr[None, :, :]) ** 2).sum(axis=-1)
        out[i : i + 65536] = d.argmin(axis=-1).astype(np.uint8)
    return out.reshape(bgr.shape[:2])

def extract_patch(gray, bgr, pts, Wp=32, Hp=48):
    H, W = gray.shape
    arr = np.asarray(pts, dtype=np.float32)
    x1, y1 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x2, y2 = float(arr[:, 0].max()), float(arr[:, 1].max())
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    # Slight 6% inset to avoid dark inter-panel gap jitter
    ix1 = max(0, int(round(x1 + 0.06 * bw))); ix2 = min(W, int(round(x2 - 0.06 * bw)))
    iy1 = max(0, int(round(y1 + 0.06 * bh))); iy2 = min(H, int(round(y2 - 0.06 * bh)))
    if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
        ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2) + 1), min(H, int(y2) + 1)
    g_p = cv2.resize(gray[iy1:iy2, ix1:ix2], (Wp, Hp), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    b_p = cv2.resize(bgr[iy1:iy2, ix1:ix2], (Wp, Hp), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return g_p, b_p, (0.5 * (x1 + x2), 0.5 * (y1 + y2), bw, bh)

gdl0 = json.loads(GDL0.read_text(encoding="utf-8"))
gdl195 = json.loads(GDL195.read_text(encoding="utf-8"))
gdl_best = json.loads(GDL_BEST.read_text(encoding="utf-8"))
v8del = json.loads(V8DEL.read_text(encoding="utf-8"))
v10del = json.loads(V10DEL.read_text(encoding="utf-8"))
v10 = json.loads(V10_P.read_text(encoding="utf-8"))["scores"]

groups = {"del195 (4% TP)": [], "only_v8_37 (~0% TP)": [], "only_v10_36 (~100% TP!)": [], "rem_hs": []}

for fn in sorted(v10.keys()):
    im = cv2.imread(str(TEST / fn))
    gray = invert_inferno_cpu(im)
    objs = gdl195[fn]
    # Extract all panel patches in this image
    patches, bpatches, boxes = [], [], []
    for o in objs:
        gp, bp, bx = extract_patch(gray, im, o["points"])
        patches.append(gp); bpatches.append(bp); boxes.append(bx)

    # Compute neighbor-aligned residual for every panel we care about
    for i, (a, b, best_o, c8, c10) in enumerate(zip(gdl0[fn], gdl195[fn], gdl_best[fn], v8del[fn], v10del[fn])):
        gname = None
        if a["label"] == "hotspot" and b["label"] == "solar_panel":
            gname = "del195 (4% TP)"
        elif b["label"] == "hotspot" and best_o["label"] == "solar_panel":
            gname = "only_v8_37 (~0% TP)"
        elif b["label"] == "hotspot" and c8["label"] == "hotspot" and c10["label"] == "solar_panel":
            gname = "only_v10_36 (~100% TP!)"
        elif best_o["label"] == "hotspot":
            gname = "rem_hs"
        if gname is None:
            continue

        cx, cy, bw, bh = boxes[i]
        # Find up to 4 immediate grid neighbors (prefer same-row left/right + same-col up/down)
        nbrs = []
        for j, (nx, ny, _, _) in enumerate(boxes):
            if j == i: continue
            dx, dy = abs(nx - cx), abs(ny - cy)
            if (dx < 1.8 * bw and dy < 0.45 * bh) or (dy < 1.6 * bh and dx < 0.45 * bw):
                nbrs.append((dx + dy, j))
        nbrs.sort()
        nbr_idxs = [j for _, j in nbrs[:4]]
        if not nbr_idxs:
            continue

        T = patches[i]
        N = np.median(np.stack([patches[j] for j in nbr_idxs], axis=0), axis=0)
        R = T - N

        # RGB-level aligned residual too (captures white-saturation inversion ring where B channel jumps!)
        TB = bpatches[i]
        NB = np.median(np.stack([bpatches[j] for j in nbr_idxs], axis=0), axis=0)
        R_rgb = np.linalg.norm(TB - NB, axis=-1)

        # Internal curvature / ring boundary (Laplacian & Sobel in interior 80%)
        inner = T[4:-4, 3:-3]
        gx = cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(inner, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        lap = np.abs(cv2.Laplacian(inner, cv2.CV_32F, ksize=3))

        # Saturation-ring detector: bright rim (white) enclosing slightly darker grayish core -> high inner RGB Sobel!
        tb_in = TB[4:-4, 3:-3]
        rgb_gx = cv2.Sobel(tb_in, cv2.CV_32F, 1, 0, ksize=3)
        rgb_gy = cv2.Sobel(tb_in, cv2.CV_32F, 0, 1, ksize=3)
        rgb_grad = np.sqrt((rgb_gx ** 2 + rgb_gy ** 2).sum(axis=-1))

        feats = {
            "res_mean": float(R.mean()),
            "res_p95": float(np.percentile(R, 95)),
            "res_p98": float(np.percentile(R, 98)),
            "res_area15": float((R > 15.0).mean()),
            "res_rgb_p95": float(np.percentile(R_rgb, 95)),
            "res_rgb_mean": float(R_rgb.mean()),
            "grad_p95": float(np.percentile(grad, 95)),
            "lap_p95": float(np.percentile(lap, 95)),
            "rgb_grad_p95": float(np.percentile(rgb_grad, 95)),
            "rgb_grad_p98": float(np.percentile(rgb_grad, 98)),
        }
        groups[gname].append(feats)

feat_names = list(groups["only_v10_36 (~100% TP!)"][0].keys())
print("=== METHOD 2: GRID NEIGHBOR-ALIGNED RESIDUAL & RING CURVATURE ===")
for f in feat_names:
    d195 = np.array([r[f] for r in groups["del195 (4% TP)"]])
    ov8 = np.array([r[f] for r in groups["only_v8_37 (~0% TP)"]])
    ov10 = np.array([r[f] for r in groups["only_v10_36 (~100% TP!)"]])
    y1 = np.array([0] * len(ov8) + [1] * len(ov10))
    s1 = np.concatenate([ov8, ov10])
    auc_v8 = roc_auc_score(y1, s1)
    y2 = np.array([0] * len(d195) + [1] * len(ov10))
    s2 = np.concatenate([d195, ov10])
    auc_195 = roc_auc_score(y2, s2)
    print(f"  {f:14s} | del195={np.median(d195):6.2f} | only_v8={np.median(ov8):6.2f} | only_v10={np.median(ov10):6.2f} | AUC(v10 vs v8)={auc_v8:.3f} | AUC(v10 vs del195)={auc_195:.3f}")
