"""WP35: train a YOLO11s on masked PV-HSD + palette-rendered competition IR, holding out competition groups.

Per fold the held-out competition groups are excluded from training; afterwards the held-out frames are
scored at module level (box centre inside module*0.9, detector_fusion.associate_boxes) for the joint model,
the PV-HSD-only masked YOLO11s (WP28) and the blob z, and module AP is reported. Checkpoint selection uses
the PV-HSD val split only, so held-out competition frames never influence training or selection.
usage: python -I scripts/wp35_joint_train.py --holdout G04 --out D:/aicup-solar/runs/wp35/hold-G04
       (--holdout none trains on all competition groups and skips the held-out evaluation)
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def module_eval(frames, models):
    import cv2
    import numpy as np
    from shapely import wkb
    from sklearn.metrics import average_precision_score
    from aicup_solar import module_split as ms
    from aicup_solar.detector_fusion import associate_boxes
    from aicup_solar.ir_blob import module_scores
    rec = {k: [] for k in ("label", "z", "small", *models)}
    for f in frames:
        polys = [wkb.loads(bytes.fromhex(h)) for h in f["polys"]]
        if not polys:
            continue
        rgb = ms.read_rgb(f["image"])
        blob = module_scores(rgb, polys)
        bgr = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        for k, m in models.items():
            r = m.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0)[0]
            rec[k] += list(associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())[0])
        rec["label"] += f["labels"]; rec["z"] += list(blob["z"]); rec["small"] += list(blob["small"])
    d = {k: np.asarray(v) for k, v in rec.items()}
    ok = ~d["small"].astype(bool); y = d["label"].astype(bool)[ok]
    return dict(modules=int(ok.sum()), positives=int(y.sum()),
                ap={k: round(float(average_precision_score(y, d[k][ok])), 3) for k in ("z", *models)} if y.any() else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", nargs="+", required=True)
    p.add_argument("--comp", type=Path, default=Path("D:/aicup-solar/runs/wp35/comp"))
    p.add_argument("--pvhsd-train", type=Path, default=Path("D:/aicup-solar/runs/wp34/train.txt"))
    p.add_argument("--pvhsd-val", type=Path, default=Path("D:/aicup-solar/runs/wp34/val.txt"))
    p.add_argument("--weights", type=Path, default=Path("D:/aicup-solar/weights/ultralytics/yolo11s.pt"))
    p.add_argument("--baseline", type=Path, default=Path("D:/aicup-solar/runs/wp28/y11s-masked/weights/best.pt"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--eval-only", action="store_true", help="skip training; evaluate the existing fold in --out")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists() and not a.eval_only:
        raise FileExistsError(a.out)
    from ultralytics import YOLO
    from aicup_solar.gpu_guard import require_idle
    require_idle()
    hold = set() if a.holdout == ["none"] else set(a.holdout)
    frames = json.loads((a.comp / "frames.json").read_text(encoding="utf-8"))
    comp_train = [f["image"] for f in frames if f["group"] not in hold]
    if not a.eval_only:
        a.out.mkdir(parents=True)
        train = a.pvhsd_train.read_text(encoding="utf-8").splitlines() + comp_train
        (a.out / "train.txt").write_text("\n".join(x for x in train if x.strip()) + "\n", encoding="utf-8")
        (a.out / "data.yaml").write_text(f"train: {(a.out / 'train.txt').as_posix()}\nval: {a.pvhsd_val.as_posix()}\nnc: 1\nnames: ['hot_spot']\n", encoding="utf-8")
        YOLO(str(a.weights)).train(data=str(a.out / "data.yaml"), epochs=a.epochs, imgsz=640, batch=16, project=str(a.out), name="model", seed=0, workers=4, verbose=False)
    # Ultralytics may rename the run directory (name=model -> yolo11s); require exactly one run.
    best = sorted(a.out.glob("*/weights/best.pt"))
    if len(best) != 1:
        raise FileNotFoundError(f"expected one best.pt under {a.out}, found {best}")
    result = dict(holdout=sorted(hold), comp_train_frames=len(comp_train), weights=str(best[0]))
    if hold:
        models = {"joint": YOLO(str(best[0])), "pvhsd_only": YOLO(str(a.baseline))}
        result["heldout"] = module_eval([f for f in frames if f["group"] in hold], models)
    (a.out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
