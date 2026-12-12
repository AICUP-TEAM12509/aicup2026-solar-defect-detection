"""Re-score a15 colour IR modules with the two PV-HSD detectors at other inference sizes / TTA (WP46 association)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
from aicup_solar.detector_fusion import associate_boxes
from ultralytics import YOLO
ROOT = Path("D:/aicup-solar"); TEST = ROOT / "data/9_30_test_set/extracted/9_30_test_set"
W = [ROOT / "runs/wp25/y11s/weights/best.pt", ROOT / "runs/wp28/y11s-masked/weights/best.pt"]
S = Path(__file__).parent
a15 = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json").read_text(encoding="utf-8"))
keys = sorted(json.loads((S / "col/cols.json").read_text()))
models = [YOLO(str(w)) for w in W]
out = {}
for cfg in [(640, False), (960, False), (1280, False), (640, True)]:
    sz, aug = cfg; tag = f"{sz}{'a' if aug else ''}"; out[tag] = {}
    for k in keys:
        im = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
        polys = [Polygon(o["points"]).buffer(0) for o in a15[k]]
        ds = []
        for m in models:
            r = m.predict(im, conf=.02, imgsz=sz, augment=aug, verbose=False, device=0)[0]
            d, _, _ = associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
            ds.append(np.asarray(d, float))
        out[tag][k] = ((ds[0] + ds[1]) / 2).tolist()
    print(tag, "done", flush=True)
json.dump(out, open(S / "det_scale.json", "w"))
ref = json.load(open("D:/aicup-solar/runs/wp46/test-obj-det.json"))
hot = {k: np.array([o["label"] == "hotspot" for o in a15[k]]) for k in keys}
r640 = np.concatenate([np.array(ref[k]) for k in keys])
H = np.concatenate([hot[k] for k in keys])
for tag, d in out.items():
    v = np.concatenate([np.array(d[k]) for k in keys])
    print(tag, "corr w/ cache", round(float(np.corrcoef(v, r640)[0, 1]), 3), "det>=.15", int((v >= .15).sum()), "of which a15 hot", int((H & (v >= .15)).sum()),
          "new (not a15 hot) >=.3", int((~H & (v >= .3)).sum()), ">=.5", int((~H & (v >= .5)).sum()))
