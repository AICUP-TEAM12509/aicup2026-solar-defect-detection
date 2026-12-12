import json
from pathlib import Path
import cv2
import numpy as np

GDL195 = Path("D:/aicup/gdl_del195.json")
V8DEL = Path("D:/aicup/gdl_v8_del.json")
V10DEL = Path("D:/aicup/gdl_del195_v10del.json")
V10_P = Path("D:/aicup/test_ir_v10_heatmap_scores.json")
V8_P = Path("D:/aicup/test_ir_v8_3arch_scores.json")
V6_P = Path("D:/aicup/test_ir_v6_physics_scores.json")
Y26_P = Path(r"C:\Users\johnl\.gemini\antigravity-cli\brain\291ba02c-5dcf-41ea-aef5-5574bd80ed49\scratch\test_ir_panels_y26.json")
TEST = Path("D:/aicup/9_30_test_set")
OUT_DIR = Path(r"C:\Users\johnl\.gemini\antigravity-cli\brain\291ba02c-5dcf-41ea-aef5-5574bd80ed49\scratch\v10_check")
OUT_DIR.mkdir(parents=True, exist_ok=True)

gdl195 = json.loads(GDL195.read_text(encoding="utf-8"))
v8del = json.loads(V8DEL.read_text(encoding="utf-8"))
v10del = json.loads(V10DEL.read_text(encoding="utf-8"))
v10 = json.loads(V10_P.read_text(encoding="utf-8"))["scores"]
v8 = json.loads(V8_P.read_text(encoding="utf-8"))
v6 = json.loads(V6_P.read_text(encoding="utf-8"))
y26 = json.loads(Y26_P.read_text(encoding="utf-8"))

def match_s(fn, pts, smap):
    yl = y26.get(fn, []); sl = smap.get(fn, [])
    if len(yl) != len(sl) or not yl: return None
    arr = np.asarray(pts, dtype=np.float32); cx, cy = arr[:,0].mean(), arr[:,1].mean()
    dists = [(cx - np.asarray(p)[:,0].mean())**2 + (cy - np.asarray(p)[:,1].mean())**2 for p in yl]
    bi = int(np.argmin(dists))
    return float(sl[bi]["s"]) if dists[bi] < 144 else None

only_v8, only_v10, overlap = [], [], []
for fn, rows in sorted(v10.items()):
    v10_by_idx = {r["idx"]: r["hm_ens"] for r in rows}
    for i, (a, b, c) in enumerate(zip(gdl195[fn], v8del[fn], v10del[fn])):
        if a["label"] != "hotspot":
            continue
        in_v8 = (b["label"] != "hotspot")
        in_v10 = (c["label"] != "hotspot")
        if not in_v8 and not in_v10:
            continue
        im = cv2.imread(str(TEST / fn))
        pts = np.asarray(a["points"], dtype=np.float32)
        H, W = im.shape[:2]
        x1, y1 = max(0, int(pts[:,0].min())), max(0, int(pts[:,1].min()))
        x2, y2 = min(W, int(pts[:,0].max())+1), min(H, int(pts[:,1].max())+1)
        sub = im[y1:y2, x1:x2]
        wf = float(((sub[:,:,2] > 235) & (sub[:,:,1] > 235)).mean())
        rec = {
            "fn": fn, "idx": i, "pts": a["points"],
            "v10": v10_by_idx.get(i, -10.0),
            "v8": match_s(fn, a["points"], v8),
            "v6": match_s(fn, a["points"], v6),
            "wf": wf,
        }
        if in_v8 and in_v10: overlap.append(rec)
        elif in_v8: only_v8.append(rec)
        else: only_v10.append(rec)

for name, arr in [("only_v8 (40)", only_v8), ("overlap (62)", overlap), ("only_v10 (36)", only_v10)]:
    v6s = [r["v6"] for r in arr if r["v6"] is not None]
    v8s = [r["v8"] for r in arr if r["v8"] is not None]
    v10s = [r["v10"] for r in arr]
    wfs = [r["wf"] for r in arr]
    print(f"{name:14s}: v6_med={np.median(v6s):+.2f} | v8_med={np.median(v8s):+.2f} | v10_med={np.median(v10s):+.2f} | white_frac_med={np.median(wfs):.2f} (p25={np.percentile(wfs,25):.2f}, p75={np.percentile(wfs,75):.2f})")

def render_grid(items, out_path, color=(0, 255, 255), n_show=12):
    idxs = np.linspace(0, len(items) - 1, min(n_show, len(items))).round().astype(int)
    tiles = []
    for i in idxs:
        r = items[i]
        im = cv2.imread(str(TEST / r["fn"]))
        pts = np.asarray(r["pts"], dtype=np.float32)
        cx, cy = int(pts[:,0].mean()), int(pts[:,1].mean())
        H, W = im.shape[:2]
        x1, y1 = max(0, cx - 55), max(0, cy - 55)
        x2, y2 = min(W, cx + 55), min(H, cy + 55)
        crop = im[y1:y2, x1:x2].copy()
        ipts = np.round(pts - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)
        cv2.polylines(crop, [ipts], True, color, 1, cv2.LINE_AA)
        tile = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, Path(r["fn"]).stem, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
        cv2.putText(tile, f"v8={r['v8']:+.1f} v6={r['v6']:+.1f} wf={r['wf']:.2f}", (4, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)
        tiles.append(tile)
    while len(tiles) % 4 != 0:
        tiles.append(np.zeros((240, 240, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[k:k+4]) for k in range(0, len(tiles), 4)])
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print("Saved", out_path)

render_grid(sorted(only_v8, key=lambda r: r["v8"]), OUT_DIR / "only_v8_40.jpg", color=(0, 255, 255))
render_grid(sorted(only_v10, key=lambda r: r["v10"]), OUT_DIR / "only_v10_36.jpg", color=(80, 120, 255))
