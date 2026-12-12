import copy
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

GDL_P = Path("D:/aicup/gdl_del195.json")
V10_P = Path("D:/aicup/test_ir_v10_heatmap_scores.json")
V8_P = Path("D:/aicup/test_ir_v8_3arch_scores.json")
Y26_P = Path(r"C:\Users\johnl\.gemini\antigravity-cli\brain\291ba02c-5dcf-41ea-aef5-5574bd80ed49\scratch\test_ir_panels_y26.json")
CHECK_SCRIPT = Path("D:/aicup/9_16_train_set/make_submission.py")

gdl = json.loads(GDL_P.read_text(encoding="utf-8"))
v10 = json.loads(V10_P.read_text(encoding="utf-8"))["scores"]
v8 = json.loads(V8_P.read_text(encoding="utf-8"))
y26 = json.loads(Y26_P.read_text(encoding="utf-8"))

def poly_center_and_area(pts):
    arr = np.asarray(pts, dtype=np.float32)
    cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    w = float(arr[:, 0].max() - arr[:, 0].min())
    h = float(arr[:, 1].max() - arr[:, 1].min())
    return cx, cy, w * h

add_keys, del_keys = set(), set()
for fn, rows in sorted(v10.items()):
    objs = gdl[fn]
    v8_list = v8.get(fn, [])
    y26_list = y26.get(fn, [])
    v8_centers = [(float(np.asarray(p)[:, 0].mean()), float(np.asarray(p)[:, 1].mean())) for p in y26_list] if len(y26_list) == len(v8_list) else []
    for r in rows:
        idx = r["idx"]
        o = objs[idx]
        lb = o["label"]
        if lb not in ("hotspot", "solar_panel"):
            continue
        cx, cy, area = poly_center_and_area(o["points"])
        s8 = None
        if v8_centers:
            dists = [(cx - x) ** 2 + (cy - y) ** 2 for x, y in v8_centers]
            bi = int(np.argmin(dists))
            if dists[bi] < 144.0:
                s8 = float(v8_list[bi]["s"])
        hm = r["hm_ens"]
        hm_max2 = max(r["each"])
        if lb == "solar_panel" and hm >= -0.60 and s8 is not None and s8 >= 1.0 and area >= 1200.0:
            add_keys.add((fn, idx))
        elif lb == "hotspot" and hm <= -3.00 and hm_max2 <= -2.70 and s8 is not None and s8 <= -2.0:
            del_keys.add((fn, idx))

print(f"Selected pools: ADD={len(add_keys)} panels ({len({k[0] for k in add_keys})} imgs), DEL={len(del_keys)} panels ({len({k[0] for k in del_keys})} imgs)")

DEFAULT_COL_REASON = "疑似旁路二極體動作或電池串內部故障，使該區段發電異常。"
ORIG_REASONS = {o.get("reason") for objs in gdl.values() for o in objs if o.get("reason")}

def build_and_verify(out_path, do_add, do_del):
    sub = copy.deepcopy(gdl)
    n_add, n_del = 0, 0
    for fn, objs in sub.items():
        if fn not in v10:
            continue
        # Find the image's own dominant hotspot reason string
        img_reasons = [o.get("reason") for o in objs if o.get("label") == "hotspot" and o.get("reason")]
        img_reason = img_reasons[0] if img_reasons else DEFAULT_COL_REASON
        for idx, o in enumerate(objs):
            if do_add and (fn, idx) in add_keys:
                o["label"] = "hotspot"
                o["reason"] = img_reason
                n_add += 1
            elif do_del and (fn, idx) in del_keys:
                o["label"] = "solar_panel"
                o.pop("reason", None)
                n_del += 1
    # Verify exact invariance of EO, gray IR, and all 7 reason groups
    for fn, objs in gdl.items():
        if fn not in v10:
            assert sub[fn] == objs, f"Non-color-IR file modified: {fn}"
    new_reasons = {o.get("reason") for objs in sub.values() for o in objs if o.get("reason")}
    assert new_reasons == ORIG_REASONS, f"Reason set changed! {len(new_reasons)} vs {len(ORIG_REASONS)}"
    empty_abn = sum(1 for objs in sub.values() for o in objs if o.get("label") in ("hotspot", "crack") and not o.get("reason"))
    assert empty_abn == 0, f"Found {empty_abn} abnormal objects with empty reason!"
    raw = json.dumps(sub, ensure_ascii=False, separators=(",", ":"))
    out_path.write_text(raw, encoding="utf-8")
    mb = out_path.stat().st_size / (1024 * 1024)
    tot_hs = sum(1 for objs in sub.values() for o in objs if o.get("label") == "hotspot")
    tot_sp = sum(1 for objs in sub.values() for o in objs if o.get("label") == "solar_panel")
    tot_cr = sum(1 for objs in sub.values() for o in objs if o.get("label") == "crack")
    print(f"Wrote {out_path.name}: {mb:.2f} MB | +{n_add} / -{n_del} | hs={tot_hs}, sp={tot_sp}, cr={tot_cr}")
    assert mb < 10.0, f"EXCEEDS 10 MB CAP: {mb:.2f} MB"
    cp = subprocess.run([sys.executable, str(CHECK_SCRIPT), "--check", str(out_path), "--test-images", r"D:\aicup\aicup2026-solar-vlm-fewshot\test_images.csv"], capture_output=True, text=True)
    print(f"  --check rc={cp.returncode}: {(cp.stdout + cp.stderr).strip().splitlines()[-1] if (cp.stdout + cp.stderr).strip() else 'OK'}")
    assert cp.returncode == 0, f"--check failed: {cp.stdout} {cp.stderr}"

build_and_verify(Path("D:/aicup/gdl_del195_v10add.json"), True, False)
build_and_verify(Path("D:/aicup/gdl_del195_v10del.json"), False, True)
build_and_verify(Path("D:/aicup/gdl_del195_v10both.json"), True, True)
