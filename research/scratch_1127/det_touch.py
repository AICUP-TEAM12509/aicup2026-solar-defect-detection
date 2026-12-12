"""GPT 11-25 item 1/2/5: do the six 800-px detector boxes that score a module actually touch the module's
frame-top pixels (T >= .98 * frame p99.9)? Also per-module count of frame-top pixels and per-frame p99.9 stats.
Writes det_touch.json rows {k, i, ntop, conf[6], touch[6]} and frame stats."""
import json, sys
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon, Point
from shapely import affinity
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "scripts"))
from wp37_warm_module import temperature_index
from ultralytics import YOLO
ROOT = Path("D:/aicup-solar"); TEST = ROOT / "data/9_30_test_set/extracted/9_30_test_set"
W = {"y11s": "wp25/y11s", "y11s_m": "wp28/y11s-masked", "y26m": "wp25/y26m", "y26m_m": "wp28/y26m-masked", "y11m": "wp25/y11m", "y11m_m": "wp34/y11m-masked"}
S = Path(__file__).parent
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
base = json.loads((R / "submissions/gsw.json").read_text(encoding="utf-8"))
keys = sorted(json.load(open(S / "palz.json", encoding="utf-8")))
D = 2  # px tolerance around a box
ims, tops, inner, fstat = {}, {}, {}, {}
for k in keys:
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR); ims[k] = bgr
    T = temperature_index(bgr, curve).astype(np.float32)
    fmax = float(np.percentile(T[T > 0], 99.9)) if (T > 0).any() else 255.
    hotpix = T >= .98 * fmax
    fstat[k] = dict(fmax=fmax, tmax=float(T.max()), frac_hot=float(hotpix[T > 0].mean()))
    tops[k], inner[k] = [], []
    for o in base[k]:
        m = np.zeros(T.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(o["points"])).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
        tops[k].append(np.argwhere(m & hotpix))  # (y, x)
        inner[k].append(affinity.scale(Polygon(o["points"]).buffer(0), .9, .9))
rows = {(k, i): dict(k=k, i=i, ntop=int(len(tops[k][i])), conf=[], touch=[]) for k in keys for i in range(len(base[k]))}
for name, w in W.items():
    mdl = YOLO(str(ROOT / "runs" / w / "weights/best.pt"))
    for k in keys:
        r = mdl.predict(ims[k], conf=.02, imgsz=800, verbose=False, device=0)[0]
        bx = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
        ctr = [Point(*xy) for xy in (bx[:, :2] + bx[:, 2:]) / 2]
        for i in range(len(base[k])):
            own = [j for j, p in enumerate(ctr) if inner[k][i].contains(p)]
            c = float(cf[own].max()) if own else 0.0
            t = 0.0
            tp = tops[k][i]
            for j in own:
                x0, y0, x1, y1 = bx[j]
                if len(tp) and ((tp[:, 1] >= x0 - D) & (tp[:, 1] <= x1 + D) & (tp[:, 0] >= y0 - D) & (tp[:, 0] <= y1 + D)).any():
                    t = max(t, float(cf[j]))
            rows[(k, i)]["conf"].append(c); rows[(k, i)]["touch"].append(t)
    print(name, "done", flush=True)
json.dump({"rows": list(rows.values()), "frames": fstat}, open(S / "det_touch.json", "w"))
print("rows", len(rows))
