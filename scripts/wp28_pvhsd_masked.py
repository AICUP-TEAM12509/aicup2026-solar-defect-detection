"""WP28: build a test-like copy of PV-HSD-2025 with everything outside the solar modules blacked out.

The competition test frames are black outside the annotated modules, while the WP25 detector was trained
on full PV-HSD frames. Modules are found exactly as in scripts/wp27_pvhsd_module_eval.py (our IR splitter,
quads within .3-3x the frame's median area and close to rectangular). Boxes whose centre falls in the
blacked-out area are dropped; frames with fewer than two kept modules are skipped. File names are kept,
so scripts/wp25_pvhsd_train.py re-splits by the same sequence hash.
usage: python -I scripts/wp28_pvhsd_masked.py --src D:/aicup-solar/external/pvhsd2025/x --dst D:/aicup-solar/external/pvhsd2025_masked
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--split-weights", type=Path, default=Path("D:/aicup-solar/runs/wp7/split/IR-fold-1.pt"))
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.dst.exists():
        raise FileExistsError(a.dst)
    import cv2
    import numpy as np
    import torch
    from shapely.geometry import Polygon
    from aicup_solar import module_split as ms
    from aicup_solar.gpu_guard import require_idle
    from aicup_solar.pvhsd import normalise_ir_frame,predict_modules,modules_mask,yolo_records

    require_idle()
    net = ms.SplitNet(pretrained=False)
    state = torch.load(a.split_weights, weights_only=True, map_location="cpu")
    net.load_state_dict(state["model"] if "model" in state else state)
    net = net.cuda().eval()
    stats = dict(images=0, written=0, skipped=0, boxes=0, boxes_kept=0)
    for part in ("train", "valid"):
        (a.dst / part / "images").mkdir(parents=True)
        (a.dst / part / "labels").mkdir(parents=True)
        for f in sorted((a.src / part / "images").glob("*.JPG")):
            stats["images"] += 1
            rgb = ms.read_rgb(str(f)); H, W = rgb.shape[:2]
            if (H, W) != (512, 640):
                rgb=normalise_ir_frame(rgb)
                if rgb is None:
                    stats["skipped"] += 1; stats["other_aspect"] = stats.get("other_aspect", 0) + 1
                    continue
                H,W=rgb.shape[:2]
                stats["resized"] = stats.get("resized", 0) + 1
            polys=predict_modules(rgb,net)
            if len(polys) < 2:
                stats["skipped"] += 1
                continue
            mask=modules_mask((H,W),polys)
            masked = cv2.cvtColor(rgb * mask[..., None], cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", masked, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError(f"encode failed {f}")
            buf.tofile(str(a.dst / part / "images" / f.name))
            label = a.src / part / "labels" / (f.stem + ".txt")
            keep = []
            if not label.exists():raise FileNotFoundError(label)
            for record in yolo_records(label.read_text().splitlines(),W,H):
                stats["boxes"] += 1
                x,y=record['center']
                if mask[min(int(y),H-1),min(int(x),W-1)]:
                    keep.append(record['line'])
            stats["boxes_kept"] += len(keep)
            (a.dst / part / "labels" / (f.stem + ".txt")).write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
            stats["written"] += 1
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
