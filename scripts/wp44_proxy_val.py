"""WP44: offline proxy for hotspot rules, so candidates are chosen locally instead of by LB probing.

The two PV-HSD detectors behind a15 (wp25/y11s, wp28/y11s-masked) never saw competition images. WP35 already
rendered every training IR frame with the ironbow palette (runs/wp35/comp/Gxx/images). Running the detectors on
those frames against the *GT* module polygons gives per-module detector scores with known labels.

extract: per GT module (solar_panel or hotspot) -> det of each detector, mean, peak position (long, short) and
         peak contrast on the original grey frame; saved to runs/wp44/modules.npz
eval:    module-level F1 of hotspot rules (threshold, edge add-back, ...) and the solar_panel F1 cost/benefit of
         relabel vs duplicate, per group and pooled. GT geometry is used, so this measures selection only.
usage: python -I scripts/wp44_proxy_val.py extract
       python -I scripts/wp44_proxy_val.py eval
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path("D:/aicup-solar")
TRAIN = ROOT / "data/9_16_train_set/extracted/9_16_train_set"
OUT = ROOT / "runs/wp44"
WEIGHTS = [ROOT / "runs/wp25/y11s/weights/best.pt", ROOT / "runs/wp28/y11s-masked/weights/best.pt"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def extract():
    import cv2
    import numpy as np
    from shapely.geometry import Polygon
    from ultralytics import YOLO
    from aicup_solar.detector_fusion import associate_boxes
    from wp38_edge_peak import peak_position
    frames = json.loads((ROOT / "runs/wp35/comp/frames.json").read_text(encoding="utf-8"))
    models = [YOLO(str(w)) for w in WEIGHTS]
    rows = []
    for fi, fr in enumerate(frames):
        sid = fr["sid"]
        lab = json.loads((TRAIN / sid.replace("/image/", "/label/").replace(".jpg", ".json")).read_text(encoding="utf-8"))
        shapes = [s for s in lab["shapes"] if s["label"] in ("solar_panel", "hotspot") and len(s["points"]) >= 3]
        if not shapes:
            continue
        polys = [Polygon(s["points"]).buffer(0) for s in shapes]
        col = cv2.imdecode(np.fromfile(fr["image"], np.uint8), cv2.IMREAD_COLOR)
        grey = cv2.imdecode(np.fromfile(str(TRAIN / sid), np.uint8), cv2.IMREAD_GRAYSCALE)
        dets = []
        for m in models:
            r = m.predict(col, conf=.02, imgsz=640, verbose=False, device=0)[0]
            d, _, _ = associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
            dets.append(np.asarray(d, float))
        for i, s in enumerate(shapes):
            pos = peak_position(grey.astype(np.float32), s["points"], contrast=True)
            rows.append((fi, fr["group"], int(s["label"] == "hotspot"), dets[0][i], dets[1][i],
                         *(pos if pos is not None else (np.nan, np.nan, np.nan))))
        if fi % 100 == 0:
            print(fi, len(rows), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    a = np.array([r[2:] for r in rows], float)
    np.savez_compressed(OUT / "modules.npz", frame=np.array([r[0] for r in rows]), group=np.array([r[1] for r in rows]),
                        hot=a[:, 0].astype(int), d0=a[:, 1], d1=a[:, 2], long=a[:, 3], short=a[:, 4], contrast=a[:, 5])
    print(json.dumps(dict(modules=len(rows), hotspots=int(a[:, 0].sum()))))


def evaluate():
    import numpy as np
    z = np.load(OUT / "modules.npz")
    hot, g = z["hot"], z["group"]
    det = (z["d0"] + z["d1"]) / 2
    edge = z["short"] >= .75

    def f1(sel, mask):
        tp = int((sel & (hot == 1) & mask).sum()); p = int((sel & mask).sum()); gt = int(((hot == 1) & mask).sum())
        return round(2 * tp / max(p + gt, 1), 4), tp, p, gt

    def panel_f1(sel, mask, dup):
        # panel predictions: every module not selected, plus selected ones when duplicated
        pred = mask & (~sel | dup)
        tp = int((pred & (hot == 0)).sum()); p = int(pred.sum()); gt = int(((hot == 0) & mask).sum())
        return round(2 * tp / max(p + gt, 1), 4)

    rules = {f"thr{t:.2f}": det >= t for t in (.05, .10, .15, .20, .25, .30, .40)}
    rules["a15_minus_edge(e1)"] = (det >= .15) & ~edge
    rules["a15_plus_edge05(x1)"] = (det >= .15) | ((det >= .05) & edge)
    rules["a15_plus_int05(x2)"] = (det >= .15) | ((det >= .05) & ~edge)
    res = {}
    for name, sel in rules.items():
        r = res[name] = {}
        for grp in ["all", "G01", "G02", "G03", "G04"]:
            m = np.ones_like(hot, bool) if grp == "all" else g == grp
            r[grp] = f1(sel, m)[0]
        m = np.ones_like(hot, bool)
        r["n_sel"] = int(sel.sum()); r["prec"] = round(float(hot[sel].mean()) if sel.any() else 0, 3)
        r["panel_relabel"] = panel_f1(sel, m, False); r["panel_dup"] = panel_f1(sel, m, True)
    from sklearn.metrics import average_precision_score
    print(json.dumps(dict(n=int(len(hot)), hot=int(hot.sum()),
                          AP_mean=round(float(average_precision_score(hot, det)), 4),
                          AP_edge_only=round(float(average_precision_score(hot[edge], det[edge])), 4),
                          AP_interior=round(float(average_precision_score(hot[~edge], det[~edge])), 4),
                          hot_edge_frac=round(float(edge[hot == 1].mean()), 3), panel_edge_frac=round(float(edge[hot == 0].mean()), 3),
                          rules=res), ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["extract", "eval"])
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    extract() if a.cmd == "extract" else evaluate()


if __name__ == "__main__":
    main()
