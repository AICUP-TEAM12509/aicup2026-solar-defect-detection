"""Apply the B1 heat-source removal test to test IR modules (gsw geometry).  Anchor per module = highest-conf
y11s-masked box (imgsz 800, like g8) whose centre lies inside the module; core / inpaint exactly as b1_hsr.py.
Writes b1_test.json {frame: [[s0, keep, area_ratio, contrast] or null per module]}.  Then compares LB-measured pools."""
import json, sys
from pathlib import Path
import numpy as np, cv2
from shapely.geometry import Polygon, Point

W = Path("D:/aicup-solar/runs/wp28/y11s-masked/weights/best.pt")
IMG = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
SZ = int(sys.argv[1]) if len(sys.argv) > 1 else 800


def iou(a, b):
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1]); x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - i + 1e-9)


def main():
    from ultralytics import YOLO
    m = YOLO(str(W)); det = lambda im: m.predict(im, conf=.02, imgsz=SZ, verbose=False, device=0)[0]
    gsw = json.load(open(S / "gsw.json", encoding="utf-8")); out = {}
    for n, (k, mods) in enumerate((k, v) for k, v in gsw.items() if "/IR/" in k):
        bgr = cv2.imdecode(np.fromfile(str(IMG / k), np.uint8), cv2.IMREAD_COLOR); h, w = bgr.shape[:2]
        r = det(bgr); B = r.boxes.xyxy.cpu().numpy(); C = r.boxes.conf.cpu().numpy()
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32); fg = bgr.max(2) > 10
        cen = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1) if len(B) else np.zeros((0, 2))
        res = []
        for o in mods:
            poly = Polygon(o["points"])
            inside = [j for j in range(len(B)) if C[j] >= .05 and poly.contains(Point(*cen[j]))]
            if not inside: res.append(None); continue
            j = max(inside, key=lambda t: C[t]); b, c = B[j], float(C[j])
            x1, y1, x2, y2 = [int(round(v)) for v in b]; x1, y1 = max(x1, 0), max(y1, 0); x2, y2 = min(x2, w), min(y2, h)
            if x2 - x1 < 3 or y2 - y1 < 3: res.append(None); continue
            pad = max(2, int(.5 * max(x2 - x1, y2 - y1)))
            X1, Y1, X2, Y2 = max(x1 - pad, 0), max(y1 - pad, 0), min(x2 + pad, w), min(y2 + pad, h)
            ring = np.ones((Y2 - Y1, X2 - X1), bool); ring[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
            rv = grey[Y1:Y2, X1:X2][ring & fg[Y1:Y2, X1:X2]]; inner = grey[y1:y2, x1:x2]
            base = np.median(rv) if len(rv) else np.median(inner); mx = inner.max()
            core = np.zeros((h, w), np.uint8); core[y1:y2, x1:x2] = (inner >= base + .5 * (mx - base)).astype(np.uint8)
            core = cv2.dilate(core, np.ones((3, 3), np.uint8)); area = int(core.sum())
            rr = det(cv2.inpaint(bgr, core, 5, cv2.INPAINT_TELEA)); bb = rr.boxes.xyxy.cpu().numpy(); cc = rr.boxes.conf.cpu().numpy()
            sh = float(cc[iou(b, bb) >= .3].max()) if len(bb) and (iou(b, bb) >= .3).any() else 0.
            res.append([c, sh / c, area / max((x2 - x1) * (y2 - y1), 1), float(mx - base)])
        out[k] = res
        if n % 100 == 0: print(n, sum(x is not None for v in out.values() for x in v), flush=True)
    Path(f"b1_test_{SZ}.json").write_text(json.dumps(out), encoding="utf-8"); print("saved")


if __name__ == "__main__":
    main()
