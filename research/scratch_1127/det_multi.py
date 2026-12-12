"""Score gq colour IR modules with all six PV-HSD detectors at several inference sizes / flip TTA."""
import json, sys
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
from aicup_solar.detector_fusion import associate_boxes
from ultralytics import YOLO
ROOT = Path("D:/aicup-solar"); TEST = ROOT / "data/9_30_test_set/extracted/9_30_test_set"
W = {"y11s": "wp25/y11s", "y11s_m": "wp28/y11s-masked", "y26m": "wp25/y26m", "y26m_m": "wp28/y26m-masked", "y11m": "wp25/y11m", "y11m_m": "wp34/y11m-masked"}
S = Path(__file__).parent
gq = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gq.json").read_text(encoding="utf-8"))
keys = sorted(json.load(open(S / "palz.json", encoding="utf-8")))
polys = {k: [Polygon(o["points"]).buffer(0) for o in gq[k]] for k in keys}
ims = {k: cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR) for k in keys}
out = {}
for name, w in W.items():
    m = YOLO(str(ROOT / "runs" / w / "weights/best.pt"))
    for sz, aug in [(640, False), (640, True), (800, False), (960, False)]:
        tag = f"{name}@{sz}{'a' if aug else ''}"; out[tag] = {}
        for k in keys:
            r = m.predict(ims[k], conf=.02, imgsz=sz, augment=aug, verbose=False, device=0)[0]
            d, _, _ = associate_boxes(polys[k], r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
            out[tag][k] = [float(x) for x in d]
        print(tag, "done", flush=True)
    json.dump(out, open(S / "det_multi.json", "w"))
m4 = json.load(open("D:/aicup-solar/runs/wp29c/mean-4.json", encoding="utf-8"))
ok = [k for k in keys if len(m4[k]["det"]) == len(gq[k])]
ref = np.concatenate([m4[k]["det"] for k in ok])
mine = np.mean([np.concatenate([out[f"{n}@640"][k] for k in ok]) for n in ["y11s", "y11s_m", "y26m", "y26m_m"]], 0)
print("repro corr with mean-4 cache", round(float(np.corrcoef(ref, mine)[0, 1]), 4), "max abs diff", round(float(np.abs(ref - mine).max()), 4))
