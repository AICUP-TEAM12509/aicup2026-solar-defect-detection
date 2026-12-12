"""ThermoSolar YOLOv9c (9 classes) per-module max confidence per class: test IR (colour -> temperature index grey) and train IR (grey)."""
import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
from shapely.geometry import Polygon
from aicup_solar.detector_fusion import associate_boxes
from wp37_warm_module import temperature_index
from ultralytics import YOLO
m = YOLO("D:/aicup-solar/external/thermosolar/Th_G_v9.pt"); NC = 9
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
pal = set(json.load(open("palz.json", encoding="utf-8")))
def score(grey, polys):
    img = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR); r = m.predict(img, conf=.01, imgsz=640, verbose=False, device=0)[0]
    xy, cf, cl = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
    out = np.zeros((len(polys), NC))
    for c in range(NC):
        s = cl == c
        if s.any(): out[:, c] = associate_boxes(polys, xy[s], cf[s])[0]
    return out.round(4).tolist(), [[*map(float, b), float(f), int(c)] for b, f, c in zip(xy, cf, cl)]
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
g8 = json.loads((R / "submissions/g8.json").read_text(encoding="utf-8"))
res, boxes = {}, {}
for k in sorted(x for x in g8 if "/IR/" in x):
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    grey = temperature_index(bgr, curve).astype(np.uint8) if k in pal else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    res[k], boxes[k] = score(grey, [Polygon(o["points"]) for o in g8[k]])
json.dump(dict(scores=res, boxes=boxes), open("ts_test.json", "w")); print("test done", len(res), flush=True)
from aicup_solar import module_split as ms
from aicup_solar.schema import samples_from_json
from wp26_audit_fusion import selected_instances
samples = [s for s in samples_from_json(Path("D:/aicup-solar/runs/wp7/prepared/train.json").read_text(encoding="utf-8")) if s.metadata["modality"] == "IR"]
tr = {}
for s in samples:
    rgb = ms.read_rgb(s.images["image"].uri); grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    idx = selected_instances(s, "train")
    sc, _ = score(grey, [s.instances[j].polygon for j in idx])
    tr[s.sample_id] = dict(group=s.group_id, scores=sc, labels=[s.instances[j].label == "hotspot" for j in idx])
json.dump(tr, open("ts_train.json", "w")); print("train done", len(tr))
