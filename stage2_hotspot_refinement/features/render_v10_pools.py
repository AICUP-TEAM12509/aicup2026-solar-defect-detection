import json
from pathlib import Path
import cv2
import numpy as np

GDL_P = Path("D:/aicup/gdl_del195.json")
V10_P = Path("D:/aicup/test_ir_v10_heatmap_scores.json")
V8_P = Path("D:/aicup/test_ir_v8_3arch_scores.json")
Y26_P = Path(r"C:\Users\johnl\.gemini\antigravity-cli\brain\291ba02c-5dcf-41ea-aef5-5574bd80ed49\scratch\test_ir_panels_y26.json")
TEST_ROOT = Path("D:/aicup/9_30_test_set")
OUT_DIR = Path(r"C:\Users\johnl\.gemini\antigravity-cli\brain\291ba02c-5dcf-41ea-aef5-5574bd80ed49\scratch\v10_check")
OUT_DIR.mkdir(parents=True, exist_ok=True)

gdl = json.loads(GDL_P.read_text(encoding="utf-8"))
v10 = json.loads(V10_P.read_text(encoding="utf-8"))["scores"]
v8 = json.loads(V8_P.read_text(encoding="utf-8"))
y26 = json.loads(Y26_P.read_text(encoding="utf-8"))

def poly_center(pts):
    arr = np.asarray(pts, dtype=np.float32)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())

hs_rows, sp_rows = [], []
for fn, rows in sorted(v10.items()):
    objs = gdl[fn]
    v8_list = v8.get(fn, [])
    y26_list = y26.get(fn, [])
    v8_centers = [poly_center(p) for p in y26_list] if len(y26_list) == len(v8_list) else []

    for r in rows:
        idx = r["idx"]
        o = objs[idx]
        lb = o["label"]
        if lb not in ("hotspot", "solar_panel"):
            continue
        s8 = None
        if v8_centers:
            cx, cy = poly_center(o["points"])
            dists = [(cx - x) ** 2 + (cy - y) ** 2 for x, y in v8_centers]
            bi = int(np.argmin(dists))
            if dists[bi] < 144.0:
                s8 = float(v8_list[bi]["s"])
        rec = {
            "fn": fn, "idx": idx, "lb": lb, "pts": o["points"],
            "hm": r["hm_ens"], "hm_full": r["hm_full"],
            "hm_min": min(r["each"]), "hm_max2": max(r["each"]),
            "s8": s8,
        }
        if lb == "hotspot":
            hs_rows.append(rec)
        else:
            sp_rows.append(rec)

print(f"Matched with v8: hs={sum(r['s8'] is not None for r in hs_rows)}/{len(hs_rows)}, sp={sum(r['s8'] is not None for r in sp_rows)}/{len(sp_rows)}")

print("\n=== JOINT ADD POOLS (sp -> hotspot) ===")
for name, pred in [
    ("v10>=+0.0 (all)", lambda r: r["hm"] >= 0.0),
    ("v10>=-0.4 (all)", lambda r: r["hm"] >= -0.4),
    ("v10>=-0.6 (all)", lambda r: r["hm"] >= -0.6),
    ("v10>=-0.6 & s8>=+1.0", lambda r: r["hm"] >= -0.6 and (r["s8"] is not None and r["s8"] >= 1.0)),
    ("v10>=-0.6 & s8>=+0.5", lambda r: r["hm"] >= -0.6 and (r["s8"] is not None and r["s8"] >= 0.5)),
    ("v10>=-0.8 & s8>=+1.5", lambda r: r["hm"] >= -0.8 and (r["s8"] is not None and r["s8"] >= 1.5)),
    ("v10>=-0.8 & s8>=+1.0", lambda r: r["hm"] >= -0.8 and (r["s8"] is not None and r["s8"] >= 1.0)),
    ("v10>=-1.0 & s8>=+1.5", lambda r: r["hm"] >= -1.0 and (r["s8"] is not None and r["s8"] >= 1.5)),
]:
    sel = [r for r in sp_rows if pred(r)]
    print(f"  {name:24s}: {len(sel):4d} panels ({len({r['fn'] for r in sel}):3d} imgs)")

print("\n=== JOINT DELETE POOLS (hotspot -> solar_panel) ===")
for name, pred in [
    ("v10<=-3.3 & max2<=-3.0", lambda r: r["hm"] <= -3.3 and r["hm_max2"] <= -3.0),
    ("v10<=-3.2 & max2<=-2.8", lambda r: r["hm"] <= -3.2 and r["hm_max2"] <= -2.8),
    ("v10<=-3.0 & s8<=-2.0", lambda r: r["hm"] <= -3.0 and (r["s8"] is not None and r["s8"] <= -2.0)),
    ("v10<=-3.0 & s8<=-1.5", lambda r: r["hm"] <= -3.0 and (r["s8"] is not None and r["s8"] <= -1.5)),
    ("v10<=-2.8 & s8<=-1.5", lambda r: r["hm"] <= -2.8 and (r["s8"] is not None and r["s8"] <= -1.5)),
    ("v10<=-2.8 & s8<=-1.0", lambda r: r["hm"] <= -2.8 and (r["s8"] is not None and r["s8"] <= -1.0)),
]:
    sel = [r for r in hs_rows if pred(r)]
    print(f"  {name:24s}: {len(sel):4d} panels ({len({r['fn'] for r in sel}):3d} imgs)")

def render_grid(items, out_path, color=(0, 255, 255), n_show=12):
    if not items:
        return
    # Sample evenly across sorted items
    if len(items) > n_show:
        idxs = np.linspace(0, len(items) - 1, n_show).round().astype(int)
        chosen = [items[i] for i in idxs]
    else:
        chosen = items
    tiles = []
    for r in chosen:
        im = cv2.imread(str(TEST_ROOT / r["fn"]))
        pts = np.asarray(r["pts"], dtype=np.float32)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        rad = 55
        H, W = im.shape[:2]
        x1, y1 = max(0, cx - rad), max(0, cy - rad)
        x2, y2 = min(W, cx + rad), min(H, cy + rad)
        crop = im[y1:y2, x1:x2].copy()
        ipts = np.round(pts - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)
        cv2.polylines(crop, [ipts], True, color, 1, cv2.LINE_AA)
        tile = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_NEAREST)
        stem = Path(r["fn"]).stem
        s8_str = f"{r['s8']:+.2f}" if r["s8"] is not None else "NA"
        cv2.putText(tile, f"{stem}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(tile, f"v10={r['hm']:+.2f} s8={s8_str}", (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1)
        tiles.append(tile)
    while len(tiles) % 4 != 0:
        tiles.append(np.zeros((240, 240, 3), dtype=np.uint8))
    rows_img = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
    grid = np.vstack(rows_img)
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"Saved {out_path} ({len(chosen)} panels from pool of {len(items)})")

add_pool = sorted([r for r in sp_rows if r["hm"] >= -0.60 and (r["s8"] is None or r["s8"] >= 0.5)], key=lambda r: -r["hm"])
del_pool = sorted([r for r in hs_rows if r["hm"] <= -3.0 and (r["s8"] is not None and r["s8"] <= -1.5)], key=lambda r: r["hm"])
render_grid(add_pool, OUT_DIR / "v10_add_pool.jpg", color=(0, 255, 255), n_show=12)
render_grid(del_pool, OUT_DIR / "v10_del_pool.jpg", color=(80, 120, 255), n_show=12)
