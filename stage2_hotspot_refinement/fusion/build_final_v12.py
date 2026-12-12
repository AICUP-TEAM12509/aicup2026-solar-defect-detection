"""Reproduce Stage 2 final v12 candidates (gdl_0870_v12p1.json & gdl_0870_v12p2.json).

Requires:
  - Stage 1 baseline & intermediate Stage 2 submissions (gdl_0868_v12m2.json, gdl_del195.json,
    gdl_v8_del.json, gdl_del195_v10del.json)
  - Stage 2 model score caches (test_ir_v11_ring_scores.json, test_ir_v12_gridres_scores.json)
  - Method 2 physical feature cache (test_ir_m2_phys_feats.json)
"""

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path


def verify_and_write(sub: dict, out_path: Path, orig_reasons: set, check_script: Path | None, test_images: Path | None):
    cur_reasons = {o.get("reason") for objs in sub.values() for o in objs if o.get("reason")}
    assert cur_reasons == orig_reasons, f"Reason groups changed: {orig_reasons ^ cur_reasons}"
    out_path.write_text(json.dumps(sub, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    mb = out_path.stat().st_size / (1024 * 1024)
    hs = sum(1 for v in sub.values() for o in v if o["label"] == "hotspot")
    msg = f"Wrote {out_path} ({mb:.2f} MB, hs={hs})"
    if check_script and check_script.exists() and test_images and test_images.exists():
        cp = subprocess.run(
            [sys.executable, str(check_script), "--check", str(out_path), "--test-images", str(test_images)],
            capture_output=True,
            text=True,
        )
        tail = (cp.stdout + cp.stderr).strip().splitlines()[-1] if (cp.stdout + cp.stderr).strip() else ""
        msg += f" | --check rc={cp.returncode}: {tail}"
        assert cp.returncode == 0, msg
    assert mb < 10.0, f"File exceeds 10 MB: {mb:.2f} MB"
    print(msg)


def main():
    ap = argparse.ArgumentParser(description="Build Stage 2 final v12p1 (Peak Public 0.87036) and v12p2 (Final Locked).")
    ap.add_argument("--work-dir", type=Path, default=Path("D:/aicup"), help="Directory containing score & intermediate JSONs")
    ap.add_argument("--check-script", type=Path, default=Path("D:/aicup/9_16_train_set/make_submission.py"))
    ap.add_argument("--test-images", type=Path, default=Path("D:/aicup/aicup2026-solar-vlm-fewshot/test_images.csv"))
    args = ap.parse_args()

    wd = args.work_dir
    base_m2 = json.loads((wd / "gdl_0868_v12m2.json").read_text(encoding="utf-8"))
    gdl195 = json.loads((wd / "gdl_del195.json").read_text(encoding="utf-8"))
    v8del = json.loads((wd / "gdl_v8_del.json").read_text(encoding="utf-8"))
    v10del = json.loads((wd / "gdl_del195_v10del.json").read_text(encoding="utf-8"))
    v12 = json.loads((wd / "test_ir_v12_gridres_scores.json").read_text(encoding="utf-8"))
    v11 = json.loads((wd / "test_ir_v11_ring_scores.json").read_text(encoding="utf-8"))
    m2 = json.loads((wd / "test_ir_m2_phys_feats.json").read_text(encoding="utf-8"))

    orig_reasons = {o.get("reason") for objs in base_m2.values() for o in objs if o.get("reason")}
    only_v10 = {
        (fn, i)
        for fn in m2
        for i, (b, c8, c10) in enumerate(zip(gdl195[fn], v8del[fn], v10del[fn]))
        if b["label"] == "hotspot" and c8["label"] == "hotspot" and c10["label"] == "solar_panel"
    }

    # --- 1) Build gdl_0870_v12p1.json (Peak Public LB 0.8703571, guarded by rgb_grad_p98 < 250) ---
    sub_p1 = copy.deepcopy(base_m2)
    n_del_p1 = 0
    for fn, rows in sorted(v12.items()):
        s12_m = {r["idx"]: r["s12"] for r in rows}
        s11_m = {r["idx"]: r["s11"] for r in v11[fn]}
        fm = m2.get(fn, {})
        for i, o in enumerate(base_m2[fn]):
            if o["label"] != "hotspot" or str(i) not in fm or i not in s11_m or i not in s12_m:
                continue
            if (fn, i) in only_v10:
                continue
            f = fm[str(i)]
            s12, s11 = s12_m[i], s11_m[i]
            if (s12 <= -1.5 and s11 <= -1.5 and f["rgb_grad_p98"] < 250.0) or (
                s11 <= -2.0 and f["res_p98"] < 35.0 and f["rgb_grad_p98"] < 230.0
            ):
                sub_p1[fn][i]["label"] = "solar_panel"
                sub_p1[fn][i].pop("reason", None)
                n_del_p1 += 1
    print(f"[v12p1] Removed {n_del_p1} guarded false positives")
    verify_and_write(sub_p1, wd / "gdl_0870_v12p1.json", orig_reasons, args.check_script, args.test_images)

    # --- 2) Build gdl_0870_v12p2.json (Final Locked Submission: Public 0.8685452 / Private 0.8360559) ---
    ring5_restore = [(fn, i) for (fn, i) in sorted(only_v10) if sub_p1[fn][i]["label"] == "solar_panel"]
    sub_p2 = copy.deepcopy(sub_p1)
    n_del_p2 = 0
    for fn, rows in sorted(v12.items()):
        s12_m = {r["idx"]: r["s12"] for r in rows}
        s11_m = {r["idx"]: r["s11"] for r in v11[fn]}
        fm = m2.get(fn, {})
        for i, o in enumerate(sub_p1[fn]):
            if o["label"] != "hotspot" or str(i) not in fm or i not in s11_m or i not in s12_m:
                continue
            if (fn, i) in only_v10:
                continue
            if s12_m[i] <= -3.0 and s11_m[i] <= -3.0:
                sub_p2[fn][i]["label"] = "solar_panel"
                sub_p2[fn][i].pop("reason", None)
                n_del_p2 += 1
    for fn, idx in ring5_restore:
        sub_p2[fn][idx]["label"] = "hotspot"
        sub_p2[fn][idx]["reason"] = gdl195[fn][idx]["reason"]
    print(f"[v12p2] Removed {n_del_p2} unguarded high-confidence FPs, restored {len(ring5_restore)} white-ring panels")
    verify_and_write(sub_p2, wd / "gdl_0870_v12p2.json", orig_reasons, args.check_script, args.test_images)


if __name__ == "__main__":
    main()
