"""WP55: score test colour IR modules (gdc polygons, submission order) with the span-augmented detector and, for a
like-for-like reference, the wp28 masked detector it was fine-tuned from.  Same association as det_multi.py.
Usage: det_span.py <weights> <tag>  -> det_span_<tag>.json {k: [score per module]}"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
from aicup_solar.detector_fusion import associate_boxes
from ultralytics import YOLO
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set"); S = Path(__file__).resolve().parent
gdc = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gdc.json").read_text(encoding="utf-8"))
keys = sorted(json.load(open(S / "palz.json", encoding="utf-8")))
w, tag = sys.argv[1], sys.argv[2]; outp = S / f"det_span_{tag}.json"; assert not outp.exists(), outp
m = YOLO(w); out = {}
for sz in (640, 800):
    for k in keys:
        polys = [Polygon(o["points"]).buffer(0) for o in gdc[k]]
        r = m.predict(cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR), conf=.02, imgsz=sz, verbose=False, device=0)[0]
        d, _, _ = associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
        out.setdefault(k, {})[str(sz)] = [float(x) for x in d]
json.dump(out, open(outp, "w")); print(tag, "modules", sum(len(v["640"]) for v in out.values()),
                                       {t: int(sum(x >= t for v in out.values() for x in v["640"])) for t in (.1, .15, .25, .4)})
