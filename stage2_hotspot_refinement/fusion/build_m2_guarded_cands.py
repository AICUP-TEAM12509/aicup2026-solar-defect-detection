import copy
import json
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np

BASE_P = Path("D:/aicup/gdl_del195_onlyv8.json")
GDL195_P = Path("D:/aicup/gdl_del195.json")
V8DEL_P = Path("D:/aicup/gdl_v8_del.json")
V10DEL_P = Path("D:/aicup/gdl_del195_v10del.json")
V11_P = Path("D:/aicup/test_ir_v11_ring_scores.json")
V10_P = Path("D:/aicup/test_ir_v10_heatmap_scores.json")
V8_P = Path("D:/aicup/test_ir_v8_3arch_scores.json")
V6_P = Path("D:/aicup/test_ir_v6_physics_scores.json")
Y26_P = Path(r"C:\Users\johnl\.gemini\antigravity-cli\brain\291ba02c-5dcf-41ea-aef5-5574bd80ed49\scratch\test_ir_panels_y26.json")
TEST_ROOT = Path("D:/aicup/9_30_test_set")
CHECK_SCRIPT = Path("D:/aicup/9_16_train_set/make_submission.py")
TEST_CSV = Path("D:/aicup/aicup2026-solar-vlm-fewshot/test_images.csv")
FEAT_CACHE = Path("D:/aicup/test_ir_m2_phys_feats.json")
OUT_VIS = Path(r"C:\Users\johnl\.gemini\antigravity-cli\brain\291ba02c-5dcf-41ea-aef5-5574bd80ed49\scratch\m2_check")
OUT_VIS.mkdir(parents=True, exist_ok=True)

# Instant 32x32x32 5-bit BGR->INFERNO 3D LUT (0.1s for all 200 images!)
lut_bgr = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.float32)
_grid = np.stack(np.meshgrid(np.arange(32)*8+4, np.arange(32)*8+4, np.arange(32)*8+4, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float32)
LUT3D = ((_grid[:, None, :] - lut_bgr[None, :, :]) ** 2).sum(axis=-1).argmin(axis=-1).astype(np.uint8).reshape(32, 32, 32)

def invert_inferno_cpu(bgr):
    return LUT3D[bgr[:, :, 0] >> 3, bgr[:, :, 1] >> 3, bgr[:, :, 2] >> 3]

def extract_patch(gray, bgr, pts, Wp=32, Hp=48):
    H, W = gray.shape
    arr = np.asarray(pts, dtype=np.float32)
    x1, y1 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x2, y2 = float(arr[:, 0].max()), float(arr[:, 1].max())
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    ix1 = max(0, int(round(x1 + 0.06 * bw))); ix2 = min(W, int(round(x2 - 0.06 * bw)))
    iy1 = max(0, int(round(y1 + 0.06 * bh))); iy2 = min(H, int(round(y2 - 0.06 * bh)))
    if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
        ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2) + 1), min(H, int(y2) + 1)
    g_p = cv2.resize(gray[iy1:iy2, ix1:ix2], (Wp, Hp), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    b_p = cv2.resize(bgr[iy1:iy2, ix1:ix2], (Wp, Hp), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return g_p, b_p, (0.5 * (x1 + x2), 0.5 * (y1 + y2), bw, bh)

base = json.loads(BASE_P.read_text(encoding="utf-8"))
gdl195 = json.loads(GDL195_P.read_text(encoding="utf-8"))
v8del = json.loads(V8DEL_P.read_text(encoding="utf-8"))
v10del = json.loads(V10DEL_P.read_text(encoding="utf-8"))
v11 = json.loads(V11_P.read_text(encoding="utf-8"))
v10 = json.loads(V10_P.read_text(encoding="utf-8"))["scores"]
v8 = json.loads(V8_P.read_text(encoding="utf-8"))
v6 = json.loads(V6_P.read_text(encoding="utf-8"))
y26 = json.loads(Y26_P.read_text(encoding="utf-8"))
orig_reasons = {o.get("reason") for objs in base.values() for o in objs if o.get("reason")}

if FEAT_CACHE.exists():
    m2_feats = json.loads(FEAT_CACHE.read_text(encoding="utf-8"))
    print("Loaded cached Method 2 physical features:", len(m2_feats), "imgs")
else:
    m2_feats = {}
    for fn in sorted(v10.keys()):
        im = cv2.imread(str(TEST_ROOT / fn))
        gray = invert_inferno_cpu(im)
        objs = base[fn]
        patches, bpatches, boxes = [], [], []
        for o in objs:
            gp, bp, bx = extract_patch(gray, im, o["points"])
            patches.append(gp); bpatches.append(bp); boxes.append(bx)
        fmap = {}
        for i, o in enumerate(objs):
            if o["label"] != "hotspot":
                continue
            cx, cy, bw, bh = boxes[i]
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
            TB = bpatches[i]
            tb_in = TB[4:-4, 3:-3]
            rgb_gx = cv2.Sobel(tb_in, cv2.CV_32F, 1, 0, ksize=3)
            rgb_gy = cv2.Sobel(tb_in, cv2.CV_32F, 0, 1, ksize=3)
            rgb_grad = np.sqrt((rgb_gx ** 2 + rgb_gy ** 2).sum(axis=-1))
            fmap[str(i)] = {
                "res_p98": round(float(np.percentile(R, 98)), 2),
                "res_p95": round(float(np.percentile(R, 95)), 2),
                "rgb_grad_p98": round(float(np.percentile(rgb_grad, 98)), 2),
                "rgb_grad_p95": round(float(np.percentile(rgb_grad, 95)), 2),
            }
        m2_feats[fn] = fmap
    FEAT_CACHE.write_text(json.dumps(m2_feats), encoding="utf-8")
    print("Computed & cached Method 2 physical features for", len(m2_feats), "imgs")

def match_s(fn, pts, smap):
    yl = y26.get(fn, []); sl = smap.get(fn, [])
    if len(yl) != len(sl) or not yl: return None
    arr = np.asarray(pts, dtype=np.float32); cx, cy = arr[:,0].mean(), arr[:,1].mean()
    dists = [(cx - np.asarray(p)[:,0].mean())**2 + (cy - np.asarray(p)[:,1].mean())**2 for p in yl]
    bi = int(np.argmin(dists))
    return float(sl[bi]["s"]) if dists[bi] < 144 else None

rem = []
only_v10_keys = set()
for fn in sorted(v10.keys()):
    for i, (b, c8, c10) in enumerate(zip(gdl195[fn], v8del[fn], v10del[fn])):
        if b["label"] == "hotspot" and c8["label"] == "hotspot" and c10["label"] == "solar_panel":
            only_v10_keys.add((fn, i))

for fn, rows in sorted(v11.items()):
    s11_map = {r["idx"]: r["s11"] for r in rows}
    v10_map = {r["idx"]: r["hm_ens"] for r in v10[fn]}
    fmap = m2_feats.get(fn, {})
    for i, o in enumerate(base[fn]):
        if o["label"] != "hotspot" or str(i) not in fmap or i not in s11_map:
            continue
        mf = fmap[str(i)]
        rem.append({
            "fn": fn, "idx": i, "pts": o["points"],
            "s11": s11_map[i], "v10": v10_map.get(i, -10.0),
            "s8": match_s(fn, o["points"], v8),
            "s6": match_s(fn, o["points"], v6),
            "res_p98": mf["res_p98"], "rgb_grad_p98": mf["rgb_grad_p98"],
            "is_only_v10": (fn, i) in only_v10_keys,
        })

tiers = [
    ("gdl_0864_m2t1.json", lambda r: r["s11"] <= -4.0 and r["s8"] is not None and r["s8"] <= -1.5 and r["res_p98"] < 28.0 and r["rgb_grad_p98"] < 200.0),
    ("gdl_0864_m2t2.json", lambda r: r["s11"] <= -3.0 and r["s8"] is not None and r["s8"] <= -1.0 and r["res_p98"] < 30.0 and r["rgb_grad_p98"] < 210.0),
    ("gdl_0864_m2t3.json", lambda r: r["s11"] <= -2.5 and r["s8"] is not None and r["s8"] <= -0.5 and r["res_p98"] < 32.0 and r["rgb_grad_p98"] < 220.0),
]

def render_grid(items, out_path):
    items = sorted(items, key=lambda r: r["rgb_grad_p98"])
    idxs = np.linspace(0, len(items) - 1, min(12, len(items))).round().astype(int)
    tiles = []
    for i in idxs:
        r = items[i]
        im = cv2.imread(str(TEST_ROOT / r["fn"]))
        pts = np.asarray(r["pts"], dtype=np.float32)
        cx, cy = int(pts[:,0].mean()), int(pts[:,1].mean())
        H, W = im.shape[:2]
        x1, y1 = max(0, cx - 55), max(0, cy - 55)
        x2, y2 = min(W, cx + 55), min(H, cy + 55)
        crop = im[y1:y2, x1:x2].copy()
        ipts = np.round(pts - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)
        cv2.polylines(crop, [ipts], True, (0, 255, 255), 1, cv2.LINE_AA)
        tile = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, Path(r["fn"]).stem, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
        cv2.putText(tile, f"res={r['res_p98']:.0f} grd={r['rgb_grad_p98']:.0f} v8={r['s8']:+.1f}", (4, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,255,255), 1)
        tiles.append(tile)
    while len(tiles) % 4 != 0:
        tiles.append(np.zeros((240, 240, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[k:k+4]) for k in range(0, len(tiles), 4)])
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print("Saved visual grid:", out_path)

for fname, pred in tiers:
    sel = [r for r in rem if pred(r)]
    n_hit_v10 = sum(1 for r in sel if r["is_only_v10"])
    n_from_ov = sum(1 for r in sel if r["v10"] <= -3.0)
    sel_keys = {(r["fn"], r["idx"]) for r in sel}
    sub = copy.deepcopy(base)
    for fn, idx in sel_keys:
        sub[fn][idx]["label"] = "solar_panel"
        sub[fn][idx].pop("reason", None)
    assert {o.get("reason") for objs in sub.values() for o in objs if o.get("reason")} == orig_reasons
    out_p = Path("D:/aicup") / fname
    out_p.write_text(json.dumps(sub, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    mb = out_p.stat().st_size / (1024 * 1024)
    hs = sum(1 for v in sub.values() for o in v if o["label"] == "hotspot")
    cp = subprocess.run([sys.executable, str(CHECK_SCRIPT), "--check", str(out_p), "--test-images", str(TEST_CSV)], capture_output=True, text=True)
    last_line = (cp.stdout + cp.stderr).strip().splitlines()[-1]
    print(f"Wrote {fname}: {mb:.2f} MB | -{len(sel)} panels (freed_from_v10<=-3: {n_from_ov}, hits_only_v10_36: {n_hit_v10}/36) -> hs={hs} | --check rc={cp.returncode}: {last_line}")
    assert mb < 10.0 and cp.returncode == 0
    if "t1" in fname:
        render_grid(sel, OUT_VIS / "m2_t1.jpg")
    elif "t2" in fname:
        render_grid(sel, OUT_VIS / "m2_t2.jpg")
