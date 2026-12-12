"""GPT B1: heat-source removal test on the legit held-out PV-HSD split (runs/wp28/val.txt, never trained on).
For every detection (conf >= .1) of the masked YOLO11s:
  s0 = original confidence
  sh = confidence after inpainting the local hot core inside the box (pixels >= ring median + .5 (max - ring median))
  sc = confidence after inpainting the same-shaped mask moved to a nearby foreground area outside the box (control)
re-detected score = max conf of new boxes with IoU >= .3 to the original box.
TP: IoU >= .3 with a GT hot_spot box, FP: max IoU < .05 (in between dropped).  Writes b1_rows.npy and prints AUCs."""
import sys, os
from pathlib import Path
import numpy as np, cv2

W = Path("D:/aicup-solar/runs/wp28/y11s-masked/weights/best.pt")
VAL = [Path(l.strip()) for l in open("D:/aicup-solar/runs/wp28/val.txt", encoding="utf-8") if l.strip()]


def iou(a, b):
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1]); x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - i + 1e-9)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg): return float("nan")
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    from scipy.stats import rankdata
    r = rankdata(allv)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    from ultralytics import YOLO
    m = YOLO(str(W))
    det = lambda im: m.predict(im, conf=.02, imgsz=640, verbose=False, device=0)[0]
    rows = []
    for n, p in enumerate(VAL):
        bgr = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR); h, w = bgr.shape[:2]
        lab = p.parent.parent / "labels" / (p.stem + ".txt")
        gt = np.array([[float(v) for v in l.split()[1:5]] for l in open(lab) if l.strip()], float).reshape(-1, 4) if lab.exists() else np.zeros((0, 4))
        gt = np.stack([(gt[:, 0] - gt[:, 2] / 2) * w, (gt[:, 1] - gt[:, 3] / 2) * h, (gt[:, 0] + gt[:, 2] / 2) * w, (gt[:, 1] + gt[:, 3] / 2) * h], 1) if len(gt) else gt
        r = det(bgr); B = r.boxes.xyxy.cpu().numpy(); C = r.boxes.conf.cpu().numpy()
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32); fg = bgr.max(2) > 10
        for b, c in zip(B, C):
            if c < .1: continue
            mi = iou(b, gt).max() if len(gt) else 0.
            tp = 1 if mi >= .3 else (0 if mi < .05 else -1)
            if tp < 0: continue
            x1, y1, x2, y2 = [int(round(v)) for v in b]; x1, y1 = max(x1, 0), max(y1, 0); x2, y2 = min(x2, w), min(y2, h)
            if x2 - x1 < 3 or y2 - y1 < 3: continue
            pad = max(2, int(.5 * max(x2 - x1, y2 - y1)))
            X1, Y1, X2, Y2 = max(x1 - pad, 0), max(y1 - pad, 0), min(x2 + pad, w), min(y2 + pad, h)
            ring = np.ones((Y2 - Y1, X2 - X1), bool); ring[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
            rv = grey[Y1:Y2, X1:X2][ring & fg[Y1:Y2, X1:X2]]; inner = grey[y1:y2, x1:x2]
            base = np.median(rv) if len(rv) else np.median(inner); mx = inner.max()
            core = np.zeros((h, w), np.uint8); core[y1:y2, x1:x2] = (inner >= base + .5 * (mx - base)).astype(np.uint8)
            core = cv2.dilate(core, np.ones((3, 3), np.uint8)); area = int(core.sum())
            if area == 0: continue
            # control: same mask shape moved by 2 box widths (try 4 directions, need >= 90% foreground and no overlap with any detection)
            ys, xs = np.nonzero(core); bw, bh = x2 - x1, y2 - y1; ctrl = None
            for dx, dy in ((2 * bw, 0), (-2 * bw, 0), (0, 2 * bh), (0, -2 * bh), (3 * bw, 0), (-3 * bw, 0)):
                nx, ny = xs + dx, ys + dy
                if nx.min() < 0 or ny.min() < 0 or nx.max() >= w or ny.max() >= h: continue
                if fg[ny, nx].mean() < .9: continue
                cb = np.array([x1 + dx, y1 + dy, x2 + dx, y2 + dy], float)
                if len(B) and iou(cb, B).max() > 0: continue
                ctrl = np.zeros((h, w), np.uint8); ctrl[ny, nx] = 1; break
            def rescore(mask):
                im = cv2.inpaint(bgr, mask, 5, cv2.INPAINT_TELEA); rr = det(im)
                bb = rr.boxes.xyxy.cpu().numpy(); cc = rr.boxes.conf.cpu().numpy()
                if not len(bb): return 0.
                k = iou(b, bb) >= .3; return float(cc[k].max()) if k.any() else 0.
            sh = rescore(core); sc = rescore(ctrl) if ctrl is not None else np.nan
            rows.append((c, sh, sc, tp, bw * bh, area, mx - base))
        if n % 100 == 0: print(n, len(rows), flush=True)
    R = np.array(rows, float); np.save("b1_rows.npy", R)
    tp, fp = R[:, 3] == 1, R[:, 3] == 0; v = ~np.isnan(R[:, 2])
    print("detections", len(R), "TP", tp.sum(), "FP", fp.sum(), "with control", v.sum())
    D = R[:, 2] - R[:, 1]; rel = (R[:, 0] - R[:, 1]) / R[:, 0]
    for nm, x in (("s0", R[:, 0]), ("sh (low=TP?)", -R[:, 1]), ("drop s0-sh", R[:, 0] - R[:, 1]), ("rel drop", rel), ("D=sc-sh", D), ("contrast", R[:, 6])):
        s = v if nm.startswith("D") else np.ones(len(R), bool)
        print(f"{nm:14s} AUC TP vs FP {auc(x[s & tp], x[s & fp]):.3f}")
    for lo, hi in ((.1, .2), (.2, .35), (.35, .5), (.5, 1.01)):
        s = (R[:, 0] >= lo) & (R[:, 0] < hi)
        print(f"s0 {lo}-{hi}: TP {int((s & tp).sum())} FP {int((s & fp).sum())} | AUC rel drop {auc(rel[s & tp], rel[s & fp]):.3f} D {auc(D[s & tp & v], D[s & fp & v]):.3f}"
              f" | mean rel drop TP {np.nanmean(rel[s & tp]):.2f} FP {np.nanmean(rel[s & fp]):.2f} | mean sc-drop TP {np.nanmean((R[:,0]-R[:,2])[s & tp & v]):.3f} FP {np.nanmean((R[:,0]-R[:,2])[s & fp & v]):.3f}")


if __name__ == "__main__":
    main()
