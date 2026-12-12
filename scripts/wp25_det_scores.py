"""WP25: per-module hotspot scores on test IR frames from the PV-HSD-2025 spot detector.

Module geometry comes from the raw-probability cache (same order as test-blob-scores.json).
Module score = max confidence of detected boxes whose centre lies in the module shrunk to 90%.
Output: {sample_id: {"det": [...], "colour": bool}} for every IR sample.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json"))
    p.add_argument("--scores", type=Path, default=Path("D:/aicup-solar/runs/wp12/test-blob-scores.json"))
    p.add_argument("--images", type=Path, default=Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set"))
    p.add_argument("--conf", type=float, default=.02)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.out.exists():
        raise FileExistsError(a.out)
    import cv2
    import numpy as np
    from shapely import wkb
    from ultralytics import YOLO
    from aicup_solar.detector_fusion import geometry_digest,associate_boxes
    from aicup_solar.gpu_guard import require_idle

    require_idle()
    model = YOLO(str(a.weights))
    cache = json.loads(a.cache.read_text(encoding="utf-8"))
    samples = {s["sample_id"]: s for s in json.loads(cache["samples"])["samples"]}
    blob = json.loads(a.scores.read_text(encoding="utf-8"))
    out = {}
    for sid, item in blob.items():
        polys = [wkb.loads(bytes.fromhex(i["wkb"])) for i in samples[sid]["instances"]]
        if len(polys) != len(item["z"]):
            raise ValueError(sid)
        bgr = cv2.imdecode(np.fromfile(str(a.images / sid), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:raise ValueError(f'Cannot decode {sid}')
        r = model.predict(bgr, conf=a.conf, imgsz=640, verbose=False,device=0)[0]
        if tuple(r.orig_shape)!=tuple(bgr.shape[:2]):raise ValueError('Detector coordinates not in original image space')
        boxes = r.boxes.xyxy.cpu().numpy(); conf = r.boxes.conf.cpu().numpy()
        det,count,_=associate_boxes(polys,boxes,conf)
        out[sid] = dict(det=det.tolist(),count=count.tolist(),colour=item["colour"],n_boxes=int(len(boxes)),geometry_sha256=geometry_digest(samples[sid]['instances']))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out), encoding="utf-8")
    col = [d for v in out.values() if v["colour"] for d in v["det"]]
    print(json.dumps({t: int(sum(d >= t for d in col)) for t in (.1, .2, .3, .4, .5)}))


if __name__ == "__main__":
    main()
