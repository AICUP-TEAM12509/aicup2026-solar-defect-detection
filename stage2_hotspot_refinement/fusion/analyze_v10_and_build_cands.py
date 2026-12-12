import json
from pathlib import Path
import numpy as np

GDL_P = Path("D:/aicup/gdl_del195.json")
V10_P = Path("D:/aicup/test_ir_v10_heatmap_scores.json")
V8_P = Path("D:/aicup/test_ir_v8_3arch_scores.json")

gdl = json.loads(GDL_P.read_text(encoding="utf-8"))
v10_raw = json.loads(V10_P.read_text(encoding="utf-8"))
v10 = v10_raw["scores"]
v8 = json.loads(V8_P.read_text(encoding="utf-8"))

print("v10 models:", v10_raw["models"], "color IR imgs:", len(v10))
# Check v8 schema
k0 = next(iter(v8))
print("v8 sample key:", k0, "entry:", str(v8[k0][0])[:160] if v8[k0] else "empty")

# Match v8 to gdl_del195 panels by exact centroid distance (since v8 was scored on y26 or gdl panels)
def poly_center(pts):
    arr = np.asarray(pts, dtype=np.float32)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())

hs_rows, sp_rows = [], []
for fn, rows in sorted(v10.items()):
    objs = gdl[fn]
    v8_list = v8.get(fn, [])
    # Build v8 center lookup if pts present, else match by index if same len
    v8_centers = None
    if v8_list and isinstance(v8_list[0], dict) and "pts" in v8_list[0]:
        v8_centers = [poly_center(r["pts"]) for r in v8_list]
    elif v8_list and isinstance(v8_list[0], dict) and "cx" in v8_list[0]:
        v8_centers = [(r["cx"], r["cy"]) for r in v8_list]

    for r in rows:
        idx = r["idx"]
        o = objs[idx]
        lb = o["label"]
        if lb not in ("hotspot", "solar_panel"):
            continue
        # Find matching v8 score
        s8 = None
        pass98 = True
        if v8_centers is not None:
            cx, cy = poly_center(o["points"])
            dists = [(cx - x) ** 2 + (cy - y) ** 2 for x, y in v8_centers]
            bi = int(np.argmin(dists))
            if dists[bi] < 100.0:  # within 10 px
                r8 = v8_list[bi]
                s8 = r8.get("s_ens", r8.get("ens", r8.get("score")))
                if "pass98" in r8:
                    pass98 = bool(r8["pass98"])
        elif len(v8_list) == len(objs):
            r8 = v8_list[idx]
            s8 = r8.get("s_ens", r8.get("ens", r8.get("score")))
            if "pass98" in r8:
                pass98 = bool(r8["pass98"])
        rec = {
            "fn": fn,
            "idx": idx,
            "lb": lb,
            "hm": r["hm_ens"],
            "hm_full": r["hm_full"],
            "hm_p95": r["hm_p95"],
            "hm_min": min(r["each"]),
            "hm_max2": max(r["each"]),
            "each": r["each"],
            "s8": s8,
            "pass98": pass98,
        }
        if lb == "hotspot":
            hs_rows.append(rec)
        else:
            sp_rows.append(rec)

hs_hm = np.array([r["hm"] for r in hs_rows])
sp_hm = np.array([r["hm"] for r in sp_rows])
n_s8 = sum(1 for r in hs_rows + sp_rows if r["s8"] is not None)
print(f"\nMatched panels: hs={len(hs_rows)}, sp={len(sp_rows)}, with_v8={n_s8}")
print(f"  v10 hm_ens on gdl_del195 hs: p10={np.percentile(hs_hm,10):.2f}, p25={np.percentile(hs_hm,25):.2f}, med={np.median(hs_hm):.2f}, p75={np.percentile(hs_hm,75):.2f}, p90={np.percentile(hs_hm,90):.2f}")
print(f"  v10 hm_ens on gdl_del195 sp: med={np.median(sp_hm):.2f}, p95={np.percentile(sp_hm,95):.2f}, p98={np.percentile(sp_hm,98):.2f}, p99={np.percentile(sp_hm,99):.2f}, p99.5={np.percentile(sp_hm,99.5):.2f}")

print("\n=== v10 STANDALONE COUNT ON 200 COLOR IR ===")
all_hm = np.concatenate([hs_hm, sp_hm])
for t in [0.5, 0.2, 0.0, -0.2, -0.4, -0.609]:
    n_tot = int((all_hm >= t).sum())
    n_in_hs = int((hs_hm >= t).sum())
    n_in_sp = int((sp_hm >= t).sum())
    print(f"  hm >= {t:+.3f}: total={n_tot:4d} (in_del195_hs={n_in_hs:4d}, NEW_in_sp={n_in_sp:4d})")

print("\n=== ADD POOLS (in gdl_del195 solar_panel) ===")
for name, fn_pred in [
    ("hm>=+0.8 & hm_min>=+0.5", lambda r: r["hm"] >= 0.8 and r["hm_min"] >= 0.5),
    ("hm>=+0.5 & hm_min>=+0.2", lambda r: r["hm"] >= 0.5 and r["hm_min"] >= 0.2),
    ("hm>=+0.3 & hm_min>= 0.0", lambda r: r["hm"] >= 0.3 and r["hm_min"] >= 0.0),
    ("hm>=+0.1 & hm_min>=-0.2", lambda r: r["hm"] >= 0.1 and r["hm_min"] >= -0.2),
    ("hm>= 0.0 & hm_min>=-0.3", lambda r: r["hm"] >= 0.0 and r["hm_min"] >= -0.3),
    ("hm>=-0.2 & hm_min>=-0.5", lambda r: r["hm"] >= -0.2 and r["hm_min"] >= -0.5),
    ("hm>=+0.2 & s8>=+1.5", lambda r: r["hm"] >= 0.2 and (r["s8"] is not None and r["s8"] >= 1.5)),
    ("hm>= 0.0 & s8>=+1.5", lambda r: r["hm"] >= 0.0 and (r["s8"] is not None and r["s8"] >= 1.5)),
    ("hm>= 0.0 & s8>=+1.0", lambda r: r["hm"] >= 0.0 and (r["s8"] is not None and r["s8"] >= 1.0)),
    ("hm>=-0.2 & s8>=+1.5", lambda r: r["hm"] >= -0.2 and (r["s8"] is not None and r["s8"] >= 1.5)),
]:
    sel = [r for r in sp_rows if fn_pred(r)]
    imgs = len({r["fn"] for r in sel})
    print(f"  {name:26s}: {len(sel):4d} panels ({imgs:3d} imgs)")

print("\n=== DELETE POOLS (in gdl_del195 hotspot) ===")
for name, fn_pred in [
    ("hm<=-3.2 & hm_max2<=-2.8", lambda r: r["hm"] <= -3.2 and r["hm_max2"] <= -2.8),
    ("hm<=-3.0 & hm_max2<=-2.5", lambda r: r["hm"] <= -3.0 and r["hm_max2"] <= -2.5),
    ("hm<=-2.7 & hm_max2<=-2.3", lambda r: r["hm"] <= -2.7 and r["hm_max2"] <= -2.3),
    ("hm<=-2.5 & hm_max2<=-2.0", lambda r: r["hm"] <= -2.5 and r["hm_max2"] <= -2.0),
    ("hm<=-2.5 & s8<=-1.5", lambda r: r["hm"] <= -2.5 and (r["s8"] is not None and r["s8"] <= -1.5)),
    ("hm<=-2.2 & s8<=-1.5", lambda r: r["hm"] <= -2.2 and (r["s8"] is not None and r["s8"] <= -1.5)),
    ("hm<=-2.0 & s8<=-1.0", lambda r: r["hm"] <= -2.0 and (r["s8"] is not None and r["s8"] <= -1.0)),
]:
    sel = [r for r in hs_rows if fn_pred(r)]
    imgs = len({r["fn"] for r in sel})
    print(f"  {name:26s}: {len(sel):4d} panels ({imgs:3d} imgs)")
