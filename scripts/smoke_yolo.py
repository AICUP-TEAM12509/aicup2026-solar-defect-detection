"""Run official coco8-seg smoke training; all artifacts belong on the data drive."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    torch.cuda.reset_peak_memory_stats()
    model = YOLO("yolo11n-seg.pt")
    start = time.perf_counter()
    model.train(data="coco8-seg.yaml", epochs=args.epochs, imgsz=320, batch=2,
                device=0, workers=args.workers, amp=True, plots=False, seed=0,
                project=str(root / "runs"), name="wp1-yolo", exist_ok=True,
                save=True, val=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    trainer = model.trainer
    best = Path(trainer.best)
    assert best.is_file(), best
    image = next(iter(sorted((root / "data" / "coco8-seg" / "images" / "val").glob("*.jpg"))))
    loaded = YOLO(str(best))
    start = time.perf_counter()
    result = loaded.predict(str(image), device=0, imgsz=320, conf=0.1, verbose=False)[0]
    torch.cuda.synchronize()
    inference = time.perf_counter() - start
    polygons = [] if result.masks is None else [p.tolist() for p in result.masks.xy]
    assert polygons and all(len(p) >= 3 for p in polygons), "No predicted polygons"
    report = dict(torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), epochs=args.epochs,
                  requested_workers=args.workers,
                  actual_train_workers=trainer.train_loader.num_workers,
                  amp_enabled=bool(trainer.amp), training_seconds=elapsed,
                  inference_seconds=inference,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  weight=str(best), image=str(image), polygon_count=len(polygons),
                  polygons=polygons)
    target = root / "runs" / "wp1-yolo-report.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "polygons"}, indent=2))


if __name__ == "__main__":
    main()
