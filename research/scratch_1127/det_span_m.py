"""Like det_span.py but the test colour IR frame is MASKED with the gdc module polygons before prediction (same input
condition as training and as the external eval55/eval56 validation).  -> det_span_m_<tag>.json {k: {"640": [score per module]}}"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
from aicup_solar.detector_fusion import associate_boxes
from aicup_solar.pvhsd import modules_mask
from ultralytics import YOLO
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set"); S = Path(__file__).resolve().parent
gdc = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gdc.json").read_text(encoding="utf-8"))
keys = sorted(json.load(open(S / "palz.json", encoding="utf-8")))
W = {"old": "D:/aicup-solar/runs/wp28/y11s-masked/weights/best.pt", "agc": "D:/aicup-solar/runs/wp55s/y11s-agc/weights/best.pt", "cam": "D:/aicup-solar/runs/wp56/y11s-cam/weights/best.pt"}
M = {t: YOLO(w) for t, w in W.items()}; out = {t: {} for t in W}; shapes = set()
for k in keys:
    polys = [Polygon(o["points"]).buffer(0) for o in gdc[k]]
    im = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR); shapes.add(im.shape)
    mk = modules_mask(im.shape[:2], [p if p.geom_type == "Polygon" else max(p.geoms, key=lambda g: g.area) for p in polys])
    masked = np.ascontiguousarray(im * mk[..., None])
    for t, m in M.items():
        r = m.predict(masked, conf=.02, imgsz=640, verbose=False, device=0)[0]
        d, _, _ = associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
        out[t][k] = {"640": [float(x) for x in d]}
for t in W:
    json.dump(out[t], open(S / f"det_span_m_{t}.json", "w"))
    print(t, {th: int(sum(x >= th for v in out[t].values() for x in v["640"])) for th in (.1, .15, .25, .4)})
print("shapes", shapes)
