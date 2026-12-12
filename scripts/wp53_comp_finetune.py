"""WP53: fine-tune the PV-HSD-trained masked YOLO11s on competition hotspot modules only.

WP35 mixed PV-HSD spot boxes and competition whole-module boxes (polygon bounds) in one class, so the
detector was asked to box a spot in one image and the whole module in another. That supervision conflict
explains its collapse (G04 module AP .923 -> .308) without proving the competition labels are unusable.
Here the two box definitions never share a head: training starts from the WP28 masked YOLO11s (PV-HSD
spot detector, thermal-pretrained features) and sees only the palette-rendered competition IR frames
(WP35 dataset: one module-sized box per hotspot polygon, hotspot-free frames as negatives).

--holdout G04 ...  excludes those groups from training and reports held-out module AP (wp35 module_eval:
                    finetuned vs PV-HSD-only vs blob z). last.pt is evaluated; held-out frames never touch
                    training or selection.
--holdout none     trains on every group and, with --test-polys/--test-keys, writes per-module scores for the
                    listed test frames (box centre inside module*0.9, detector_fusion.associate_boxes).
usage: python -I scripts/wp53_comp_finetune.py --holdout G04 --out D:/aicup-solar/runs/wp53/hold-G04
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", nargs="+", required=True)
    p.add_argument("--comp", type=Path, default=Path("D:/aicup-solar/runs/wp35/comp"))
    p.add_argument("--init", type=Path, default=Path("D:/aicup-solar/runs/wp28/y11s-masked/weights/best.pt"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test-root", type=Path, default=Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set"))
    p.add_argument("--test-polys", type=Path, help="submission JSON whose polygons define the test modules")
    p.add_argument("--test-keys", type=Path, help="JSON list of test image keys to score")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    from ultralytics import YOLO
    from aicup_solar.gpu_guard import require_idle
    from wp35_joint_train import module_eval
    require_idle()
    hold = set() if a.holdout == ["none"] else set(a.holdout)
    frames = json.loads((a.comp / "frames.json").read_text(encoding="utf-8"))
    groups = {f["group"] for f in frames}
    if not hold <= groups:
        raise ValueError(f"unknown holdout groups {sorted(hold - groups)}")
    train = [f["image"] for f in frames if f["group"] not in hold]
    a.out.mkdir(parents=True)
    (a.out / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    # Ultralytics needs a val split; it only drives logging here because last.pt is what gets evaluated.
    (a.out / "val.txt").write_text("\n".join(train[::8]) + "\n", encoding="utf-8")
    (a.out / "data.yaml").write_text(f"train: {(a.out / 'train.txt').as_posix()}\nval: {(a.out / 'val.txt').as_posix()}\nnc: 1\nnames: ['hotspot_module']\n", encoding="utf-8")
    YOLO(str(a.init)).train(data=str(a.out / "data.yaml"), epochs=a.epochs, imgsz=640, batch=16, project=str(a.out), name="model",
                            seed=0, workers=4, verbose=False)
    last = sorted(a.out.glob("*/weights/last.pt"))
    if len(last) != 1:
        raise FileNotFoundError(f"expected one last.pt under {a.out}, found {last}")
    result = dict(holdout=sorted(hold), train_frames=len(train), init=str(a.init), weights=str(last[0]), epochs=a.epochs)
    if hold:
        models = {"finetuned": YOLO(str(last[0])), "pvhsd_only": YOLO(str(a.init))}
        result["heldout"] = module_eval([f for f in frames if f["group"] in hold], models)
    elif a.test_polys and a.test_keys:
        import cv2
        import numpy as np
        from shapely.geometry import Polygon
        from aicup_solar.detector_fusion import associate_boxes
        sub = json.loads(a.test_polys.read_text(encoding="utf-8"))
        keys = json.loads(a.test_keys.read_text(encoding="utf-8"))
        model = YOLO(str(last[0])); scores = {}
        for k in sorted(keys):
            bgr = cv2.imdecode(np.fromfile(str(a.test_root / k), np.uint8), cv2.IMREAD_COLOR)
            polys = [Polygon(o["points"]) for o in sub[k]]
            r = model.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0)[0]
            scores[k] = [float(x) for x in associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())[0]]
        (a.out / "test_scores.json").write_text(json.dumps(scores), encoding="utf-8")
        result["test_frames"] = len(scores)
    (a.out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
