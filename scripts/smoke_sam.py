"""Test a SAM 2.1 box prompt on the official coco8-seg smoke image."""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar"))
    args = parser.parse_args()
    root = args.root
    previous = json.loads((root / "runs/wp1-yolo-report.json").read_text())
    image = np.array(Image.open(previous["image"]).convert("RGB"), copy=True)
    points = np.asarray(previous["polygons"][0])
    box = np.concatenate([points.min(axis=0), points.max(axis=0)]).astype(np.float32)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml",
                       str(root / "weights/sam2.1_hiera_tiny.pt"), device="cuda")
    predictor = SAM2ImagePredictor(model)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(box=box, multimask_output=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    assert masks.shape == (1, *image.shape[:2]) and masks.any()
    np.save(root / "runs/wp1-sam-mask.npy", masks.astype(bool))
    report = dict(success=True, config="sam2.1_hiera_tiny", image=previous["image"],
                  box=box.tolist(), mask_shape=list(masks.shape),
                  mask_area=int(masks.sum()), scores=scores.tolist(),
                  load_seconds=load_seconds, inference_seconds=elapsed,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  cuda_extension_present=importlib.util.find_spec("sam2._C") is not None)
    (root / "runs/wp1-sam-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
