"""WP27: module-level hotspot validation on PV-HSD-2025 (same DJI ironbow camera as the test colour frames).

Modules come from our IR splitter (fold-1); quads outside .3-3x the frame's median area or far from
rectangular are dropped, and everything outside the kept modules is blacked out as in the test set.
Each module gets the blob z (ir_blob) and the max confidence of the PV-HSD detectors (box centre inside the
module scaled to 90%, as in wp25_det_scores). Label = a PV-HSD hot_spot box centre inside module*0.9.
Only the sequence-held-out val split (runs/wp25/val.txt) is used, so detector numbers are out-of-sequence.
Outputs per-module arrays (npz, private) and prints AP / added-module precision bands.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def evaluate(files, split_weights, detectors):
    import cv2
    import numpy as np
    import torch
    from shapely import affinity
    from shapely.geometry import Point, Polygon
    from ultralytics import YOLO
    from aicup_solar import module_split as ms
    from aicup_solar.detector_fusion import associate_boxes
    from aicup_solar.ir_blob import module_scores
    from aicup_solar.pvhsd import normalise_ir_frame,predict_modules,modules_mask,yolo_records,module_labels

    net = ms.SplitNet(pretrained=False)
    state = torch.load(split_weights, weights_only=True, map_location="cpu")
    net.load_state_dict(state["model"] if "model" in state else state)
    net = net.cuda().eval()
    models = {k: YOLO(str(v)) for k, v in detectors.items()}
    rec = {k: [] for k in ("img", "z", "small", "label", "marea", *models)}
    spots = spots_kept = 0
    for n, f in enumerate(files):
        rgb = normalise_ir_frame(ms.read_rgb(str(f)))
        if rgb is None:continue
        H,W=rgb.shape[:2];polys=predict_modules(rgb,net)
        if len(polys) < 2:
            continue
        mask=modules_mask((H,W),polys)
        masked = rgb * mask[..., None]
        blob = module_scores(masked, polys)
        bgr = np.ascontiguousarray(cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
        det = {}
        for k, model in models.items():
            # A detector NAME ending in "+tta" runs Ultralytics test-time augmentation (flips + scales).
            r = model.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0, augment=k.endswith("+tta"))[0]
            if tuple(r.orig_shape) != (H, W):
                raise ValueError("detector output not in original coordinates")
            det[k] = associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())[0]
        label_file = f.parent.parent / "labels" / (f.stem + ".txt")
        if not label_file.exists():raise FileNotFoundError(label_file)
        records=yolo_records(label_file.read_text().splitlines(),W,H)
        centres=[Point(*r['center']) for r in records];labels=module_labels(polys,[r['center'] for r in records])
        inner = [affinity.scale(p, .9, .9) for p in polys]
        spots += len(centres); spots_kept += sum(any(i.contains(c) for i in inner) for c in centres)
        for j, p in enumerate(polys):
            rec["img"].append(n); rec["z"].append(float(blob["z"][j])); rec["small"].append(bool(blob["small"][j]))
            rec["label"].append(bool(labels[j])); rec["marea"].append(p.area)
            for k in models:
                rec[k].append(float(det[k][j]))
    return {k: np.array(v) for k, v in rec.items()}, dict(spots=spots, spots_in_kept_modules=spots_kept)


def summarise(d, names):
    import numpy as np
    from sklearn.metrics import average_precision_score
    ok = ~d["small"]; y = d["label"]

    def counted(m):
        m = m & ok; n = int(m.sum()); tp = int((m & y).sum())
        return dict(n=n, tp=tp, precision=round(tp / n, 3) if n else None)
    out = dict(modules=int(ok.sum()), positives=int((y & ok).sum()),
               ap={k: round(float(average_precision_score(y[ok], d[k][ok])), 3) for k in ("z", *names)},
               blob={f"z>={t}": counted(d["z"] >= t) for t in (4, 6, 8, 10)})
    for k in names:
        edges = [.1, .2, .3, .4, .5, 1.01]
        out[f"{k}_added_z<6_bands"] = {f"[{a},{b})": counted((d[k] >= a) & (d[k] < b) & (d["z"] < 6)) for a, b in zip(edges, edges[1:])}
        out[f"{k}_added_z<6_cumulative"] = {f">={t}": counted((d[k] >= t) & (d["z"] < 6)) for t in (.2, .3, .4)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", type=Path, default=Path("D:/aicup-solar/runs/wp25/val.txt"))
    p.add_argument("--split-weights", type=Path, default=Path("D:/aicup-solar/runs/wp7/split/IR-fold-1.pt"))
    p.add_argument("--detector", nargs=2, action="append", metavar=("NAME", "WEIGHTS"))
    p.add_argument("--out", type=Path, required=True, help="npz with per-module arrays (private, outside Git)")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    import numpy as np
    from aicup_solar.gpu_guard import require_idle
    require_idle()
    detectors = dict(a.detector or [("y11s", "D:/aicup-solar/runs/wp25/y11s/weights/best.pt"), ("y26m", "D:/aicup-solar/runs/wp25/y26m/weights/best.pt")])
    files = [Path(l.strip()) for l in a.list.read_text(encoding="utf-8").splitlines() if l.strip()]
    rec, coverage = evaluate(files, a.split_weights, detectors)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **rec)
    print(json.dumps(dict(images=len(files), **coverage, **summarise(rec, list(detectors))), indent=1))


if __name__ == "__main__":
    main()
