import copy
import json
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np

BASE_P = Path("D:/aicup/gdl_del195_onlyv8.json")
V11_P = Path("D:/aicup/test_ir_v11_ring_scores.json")
V10_P = Path("D:/aicup/test_ir_v10_heatmap_scores.json")
V8_P = Path("D:/aicup/test_ir_v8_3arch_scores.json")
V6_P = Path("D:/aicup/test_ir_v6_physics_scores.json")
Y26_P = Path(r"C:\Users\johnl\.gemini\antigravity-cli\brain\291ba02c-5dcf-41ea-aef5-5574bd80ed49\scratch\test_ir_panels_y26.json")
CHECK_SCRIPT = Path("D:/aicup/9_16_train_set/make_submission.py")
TEST_CSV = Path("D:/aicup/aicup2026-solar-vlm-fewshot/test_images.csv")
TEST_ROOT = Path("D:/aicup/9_30_test_set")
OUT_VIS = Path(r"C:\Users\johnl\.gemini\antigravity-cli\brain\291ba02c-5dcf-41ea-aef5-5574bd80ed49\scratch\v11_check")
OUT_VIS.mkdir(parents=True, exist_ok=True)

base = json.loads(BASE_P.read_text(encoding="utf-8"))
v11 = json.loads(V11_P.read_text(encoding="utf-8"))
v10 = json.loads(V10_P.read_text(encoding="utf-8"))["scores"]
v8 = json.loads(V8_P.read_text(encoding="utf-8"))
v6 = json.loads(V6_P.read_text(encoding="utf-8"))
y26 = json.loads(Y26_P.read_text(encoding="utf-8"))
orig_reasons = {o.get("reason") for objs in base.values() for o in objs if o.get("reason")}

def match_s(fn, pts, smap):
    yl = y26.get(fn, []); sl = smap.get(fn, [])
    if len(yl) != len(sl) or not yl: return None
    arr = np.asarray(pts, dtype=np.float32); cx, cy = arr[:,0].mean(), arr[:,1].mean()
    dists = [(cx - np.asarray(p)[:,0].mean())**2 + (cy - np.asarray(p)[:,1].mean())**2 for p in yl]
    bi = int(np.argmin(dists))
    return float(sl[bi]["s"]) if dists[bi] < 144 else None

rem = []
for fn, rows in sorted(v11.items()):
    s11_map = {r["idx"]: r["s11"] for r in rows}
    v10_map = {r["idx"]: r["hm_ens"] for r in v10[fn]}
    for i, o in enumerate(base[fn]):
        if o["label"] != "hotspot" or i not in s11_map:
            continue
        rem.append({
            "fn": fn, "idx": i, "pts": o["points"],
            "s11": s11_map[i],
            "v10": v10_map.get(i, -10.0),
            "s8": match_s(fn, o["points"], v8),
            "s6": match_s(fn, o["points"], v6),
        })

tiers = [
    ("gdl_0864_v11t1_del54.json", lambda r: r["s11"] <= -2.5 and r["s8"] is not None and r["s8"] <= -1.0 and r["v10"] > -3.0 and r["s6"] is not None and r["s6"] < 0.0),
    ("gdl_0864_v11t2_del76.json", lambda r: r["s11"] <= -3.5 and r["s8"] is not None and r["s8"] <= -1.5 and r["v10"] > -3.0),
    ("gdl_0864_v11t3_del103.json", lambda r: r["s11"] <= -3.0 and r["s8"] is not None and r["s8"] <= -1.0 and r["v10"] > -3.0),
]

def render_grid(items, out_path):
    items = sorted(items, key=lambda r: r["s11"])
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
        s6s = f"{r['s6']:+.1f}" if r["s6"] is not None else "NA"
        cv2.putText(tile, f"v11={r['s11']:+.1f} v8={r['s8']:+.1f} v6={s6s}", (4, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,255,255), 1)
        tiles.append(tile)
    while len(tiles) % 4 != 0:
        tiles.append(np.zeros((240, 240, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[k:k+4]) for k in range(0, len(tiles), 4)])
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print("Saved visual grid:", out_path)

for fname, pred in tiers:
    sel = [r for r in rem if pred(r)]
    sel_keys = {(r["fn"], r["idx"]) for r in sel}
    sub = copy.deepcopy(base)
    for fn, idx in sel_keys:
        sub[fn][idx]["label"] = "solar_panel"
        sub[fn][idx].pop("reason", None)
    new_reasons = {o.get("reason") for objs in sub.values() for o in objs if o.get("reason")}
    assert new_reasons == orig_reasons, "Reason set changed!"
    out_p = Path("D:/aicup") / fname
    out_p.write_text(json.dumps(sub, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    mb = out_p.stat().st_size / (1024 * 1024)
    hs = sum(1 for v in sub.values() for o in v if o["label"] == "hotspot")
    cp = subprocess.run([sys.executable, str(CHECK_SCRIPT), "--check", str(out_p), "--test-images", str(TEST_CSV)], capture_output=True, text=True)
    last_line = (cp.stdout + cp.stderr).strip().splitlines()[-1]
    print(f"Wrote {fname}: {mb:.2f} MB | -{len(sel)} panels -> hs={hs} | --check rc={cp.returncode}: {last_line}")
    assert mb < 10.0 and cp.returncode == 0
    if "t1" in fname:
        render_grid(sel, OUT_VIS / "v11_t1_del54.jpg")
    elif "t3" in fname:
        render_grid(sel, OUT_VIS / "v11_t3_del103.jpg")
