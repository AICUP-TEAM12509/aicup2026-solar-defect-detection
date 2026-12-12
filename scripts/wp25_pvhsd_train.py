"""WP25: train a thermal hotspot spot detector on the external PV-HSD-2025 dataset.

PV-HSD-2025 (DJI Mavic 3T, 640x512 ironbow-style renders, YOLO boxes, single class hot_spot).
Its file names are <sequence>_<frame>; the shipped train/valid split shares 745 sequences
(neighbouring frames overlap), so we re-split by sequence id with a deterministic hash.

Run from a directory holding yolo11n.pt (ultralytics' AMP check loads it by name).
usage: python -I scripts/wp25_pvhsd_train.py --data D:/aicup-solar/external/pvhsd2025/x \
         --out D:/aicup-solar/runs/wp25 --weights D:/aicup-solar/weights/ultralytics/yolo11s.pt
"""
import argparse
import hashlib
import json
from pathlib import Path


def is_val(seq, frac):
    return int(hashlib.sha256(seq.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--name", default="y11s")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--val-frac", type=float, default=.15)
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    imgs = sorted(list((a.data / "train/images").glob("*.JPG")) + list((a.data / "valid/images").glob("*.JPG")))
    split = {"train": [], "val": []}
    for f in imgs:
        split["val" if is_val(f.stem.split("_")[0], a.val_frac) else "train"].append(f.resolve().as_posix())
    for k, v in split.items():
        (a.out / f"{k}.txt").write_text("\n".join(v) + "\n", encoding="utf-8")
    yaml = a.out / "pvhsd.yaml"
    yaml.write_text(f"train: {(a.out / 'train.txt').as_posix()}\nval: {(a.out / 'val.txt').as_posix()}\nnc: 1\nnames: ['hot_spot']\n",
                    encoding="utf-8")
    print(json.dumps({k: len(v) for k, v in split.items()}), flush=True)

    from ultralytics import YOLO

    model = YOLO(str(a.weights))
    model.train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=str(a.out), name=a.name,
                exist_ok=False, seed=0, deterministic=True, workers=4, patience=20, cos_lr=True,
                hsv_h=0.0, hsv_s=0.3, hsv_v=0.3, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10,
                plots=False, verbose=False)


if __name__ == "__main__":
    main()
