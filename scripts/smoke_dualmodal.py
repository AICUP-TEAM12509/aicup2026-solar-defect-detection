"""Synthetic multichannel YOLO segmentation mechanics, never task quality."""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.augment import RandomHSV, RandomPerspective, LetterBox, Format
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.patches import imread


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, choices=[4, 6], required=True)
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar"))
    args = parser.parse_args()
    root = args.root.resolve()
    os.chdir(root)
    c = args.channels
    data = root / "data" / f"wp2-synthetic-{c}ch"
    rng = np.random.default_rng(0)
    sample = None
    for split, count in [("train", 8), ("val", 2)]:
        (data / "images" / split).mkdir(parents=True, exist_ok=True)
        (data / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            x, y = map(int, rng.integers(25, 70, 2))
            rgb = np.full((256, 256, 3), 20, np.uint8)
            rgb[y:y+128, x:x+128] = (210, 100, 50)
            ir = np.full((256, 256, 1), 40, np.uint8)
            ir[y:y+128, x:x+128] = 230
            image = np.concatenate([rgb, ir if c == 4 else np.repeat(ir, 3, axis=2)], axis=2)
            path = data / "images" / split / f"{i:02}.tiff"
            assert cv2.imwritemulti(str(path), [image[..., k] for k in range(c)])
            np.testing.assert_array_equal(imread(path, cv2.IMREAD_UNCHANGED), image)
            polygon = np.array([[x, y], [x+128, y], [x+128, y+128], [x, y+128]]) / 256
            (data / "labels" / split / f"{i:02}.txt").write_text("0 " + " ".join(map(str, polygon.ravel())))
            if split == "val" and i == 0:
                sample = image
    dataset = data / "dataset.yaml"
    dataset.write_text(yaml.safe_dump(dict(path=str(data), train="images/train", val="images/val",
                                          channels=c, names={0: "synthetic_rectangle"})))
    pretrained = YOLO(str(root / "yolo11n-seg.pt"))
    probe = SegmentationModel("yolo11n-seg.yaml", ch=c, nc=80, verbose=False)
    extra_before = probe.model[0].conv.weight[:, 3:].detach().clone()
    probe.load(pretrained.model, verbose=False)
    assert torch.equal(probe.model[0].conv.weight[:, :3], pretrained.model.model[0].conv.weight)
    assert torch.equal(probe.model[0].conv.weight[:, 3:], extra_before)
    report = dict(channels=c, first_rgb_weights_copied=True, extra_weights_unchanged_random=True)
    del probe
    # Equal bands must stay equal through geometric augmentation and borders.
    equal = np.repeat(sample[..., 3:4], c, axis=2)
    np.testing.assert_array_equal(RandomHSV(.9, .9, .9)({"img": sample.copy()})["img"], sample)
    affine = RandomPerspective(translate=.1, scale=.2)
    labels = {"img": equal.copy()}
    warped = affine.apply_image(labels, affine.get_params(labels))["img"]
    assert all(np.array_equal(warped[..., 0], warped[..., k]) for k in range(c))
    padded = LetterBox((288, 320))(image=equal)
    assert all(np.array_equal(padded[..., 0], padded[..., k]) for k in range(c))
    np.testing.assert_array_equal(Format()._format_img(sample).numpy(), sample.transpose(2, 0, 1))
    report["augmentation_probes"] = "HSV bypass, shared affine/border, letterbox, channel order PASS"
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pretrained.train(data=str(dataset), epochs=3, imgsz=256, batch=2, workers=2, device=0,
                     amp=True, plots=False, seed=0, hsv_h=0, hsv_s=0, hsv_v=0,
                     mosaic=1, close_mosaic=0, fliplr=.5, flipud=.5, scale=.2,
                     project=str(root / "runs"), name=f"wp2-{c}ch", exist_ok=True)
    torch.cuda.synchronize()
    report.update(training_seconds=time.perf_counter()-start,
                  workers=pretrained.trainer.train_loader.num_workers,
                  amp=bool(pretrained.trainer.amp),
                  training_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  training_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    model = YOLO(str(pretrained.trainer.best))
    assert model.model.model[0].conv.in_channels == c
    start = time.perf_counter()
    result = model.predict(sample, imgsz=256, conf=.001, max_det=5, device=0, verbose=False)[0]
    torch.cuda.synchronize()
    polygons = [] if result.masks is None else [p.tolist() for p in result.masks.xy if len(p) >= 3]
    assert polygons, "No nondegenerate polygons even at smoke threshold .001"
    report.update(inference_seconds=time.perf_counter()-start, polygons=polygons, confidence=.001)
    # Segment model explicitly warns/falls back instead of actually doing TTA.
    model.predict(sample, imgsz=256, conf=.001, max_det=5, device=0, augment=True, verbose=False)
    report["tta"] = "requested; inspect warning: segmentation falls back to single-scale"
    exported = model.export(format="torchscript", imgsz=256, batch=1, device=0, half=False)
    traced = torch.jit.load(str(exported), map_location="cuda")
    tensor = torch.from_numpy(sample.transpose(2, 0, 1).copy()).unsqueeze(0).float().cuda()/255
    with torch.inference_mode():
        outputs = traced(tensor)
    def shapes(value):
        if isinstance(value, torch.Tensor):
            assert torch.isfinite(value).all()
            return list(value.shape)
        return [shapes(v) for v in value]
    report.update(torchscript=str(exported), exported_output_shapes=shapes(outputs))
    (root / "runs" / f"wp2-{c}ch-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "polygons"}, indent=2))


if __name__ == "__main__":
    main()
