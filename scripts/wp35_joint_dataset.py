"""WP35: render the competition training IR frames with the test ironbow palette as a YOLO dataset.

WP25-WP34 detectors learn PV-HSD's idea of a hotspot. On LB r1 the colour-frame additions have roughly 35-40%
precision while PV-HSD says about 75%, so the label definitions differ. This script builds the competition
side of a joint training set: every training IR frame (all groups, so hotspot-free groups act as negatives)
is rendered through the WP26 test palette curve (wp26_audit_fusion.render), and each hotspot polygon becomes
one YOLO box. Output layout: <dst>/<group>/images/*.jpg and <dst>/<group>/labels/*.txt, plus frames.json with
the module polygons and labels per frame (for held-out module AP). Only training data is used.
usage: python -I scripts/wp35_joint_dataset.py --dst D:/aicup-solar/runs/wp35/comp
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
    p.add_argument("--train", type=Path, default=Path("D:/aicup-solar/runs/wp7/prepared/train.json"))
    p.add_argument("--curve", type=Path, default=Path("D:/aicup-solar/runs/wp26/test_palette_curve.npy"))
    p.add_argument("--dst", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.dst.exists():
        raise FileExistsError(a.dst)
    import cv2
    import numpy as np
    from aicup_solar import module_split as ms
    from aicup_solar.schema import samples_from_json
    from wp26_audit_fusion import render, selected_instances

    curve = np.load(a.curve)
    samples = [s for s in samples_from_json(a.train.read_text(encoding="utf-8")) if s.metadata["modality"] == "IR"]
    frames, stats = [], {}
    for s in samples:
        rgb = render(ms.read_rgb(s.images["image"].uri), curve)
        H, W = rgb.shape[:2]
        out = a.dst / s.group_id
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "labels").mkdir(parents=True, exist_ok=True)
        name = Path(s.images["image"].uri.split(":", 1)[-1]).stem
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError(f"encode failed {name}")
        buf.tofile(str(out / "images" / f"{name}.jpg"))
        lines = []
        for o in s.instances:
            if o.label != "hotspot":
                continue
            x0, y0, x1, y1 = o.polygon.bounds
            x0, x1 = max(0., x0), min(float(W), x1)
            y0, y1 = max(0., y0), min(float(H), y1)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        idx = selected_instances(s, "train")
        frames.append(dict(sid=s.sample_id, group=s.group_id, image=str(out / "images" / f"{name}.jpg"),
                           polys=[s.instances[j].polygon.wkb_hex for j in idx],
                           labels=[s.instances[j].label == "hotspot" for j in idx]))
        g = stats.setdefault(s.group_id, dict(frames=0, boxes=0))
        g["frames"] += 1; g["boxes"] += len(lines)
    (a.dst / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
