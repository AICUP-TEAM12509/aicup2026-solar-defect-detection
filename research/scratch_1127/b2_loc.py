"""GPT B2: localisation consensus of the six PV-HSD detectors on the held-out PV-HSD split (wp28 val.txt; none of the
six trained on it, no sequence overlap).  Anchor = every y11s-masked detection with conf >= .1 (TP: IoU >= .3 with GT,
FP: max IoU < .05).  For each other detector, take its highest-conf box whose centre lies within the anchor box grown 2x.
Features: mean conf of the six, number firing, centre spread / anchor size, mean pairwise IoU, size log-ratio spread.
Prints AUC (TP vs FP) of each feature overall and within mean-conf strata.  Writes b2_rows.npy."""
from pathlib import Path
import numpy as np, cv2
from scipy.stats import rankdata
R = Path("D:/aicup-solar/runs")
WS = [R / "wp28/y11s-masked", R / "wp25/y11s", R / "wp25/y11m", R / "wp25/y26m", R / "wp28/y26m-masked", R / "wp34/y11m-masked"]
VAL = [Path(l.strip()) for l in open(R / "wp28/val.txt", encoding="utf-8") if l.strip()]


def iou(a, b):
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1]); x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - i + 1e-9)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float); pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg): return float("nan")
    r = rankdata(np.concatenate([pos, neg])); return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    from ultralytics import YOLO
    models = [YOLO(str(w / "weights/best.pt")) for w in WS]
    rows = []
    for n, p in enumerate(VAL):
        bgr = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR); h, w = bgr.shape[:2]
        lab = p.parent.parent / "labels" / (p.stem + ".txt")
        gt = np.array([[float(v) for v in l.split()[1:5]] for l in open(lab) if l.strip()], float).reshape(-1, 4) if lab.exists() else np.zeros((0, 4))
        gt = np.stack([(gt[:, 0] - gt[:, 2] / 2) * w, (gt[:, 1] - gt[:, 3] / 2) * h, (gt[:, 0] + gt[:, 2] / 2) * w, (gt[:, 1] + gt[:, 3] / 2) * h], 1) if len(gt) else gt
        out = []
        for m in models:
            r = m.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0)[0]; out.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
        B0, C0 = out[0]
        for b, c in zip(B0, C0):
            if c < .1: continue
            mi = iou(b, gt).max() if len(gt) else 0.
            tp = 1 if mi >= .3 else (0 if mi < .05 else -1)
            if tp < 0: continue
            cx, cy, bw, bh = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]; sz = np.sqrt(bw * bh)
            confs, boxes = [float(c)], [b]
            for Bk, Ck in out[1:]:
                if len(Bk):
                    kc = np.stack([(Bk[:, 0] + Bk[:, 2]) / 2, (Bk[:, 1] + Bk[:, 3]) / 2], 1)
                    ok = (np.abs(kc[:, 0] - cx) <= bw) & (np.abs(kc[:, 1] - cy) <= bh)
                    if ok.any():
                        j = np.flatnonzero(ok)[Ck[ok].argmax()]; confs.append(float(Ck[j])); boxes.append(Bk[j]); continue
                confs.append(0.); boxes.append(None)
            bx = np.array([x for x in boxes if x is not None]); cs = np.array(confs)
            cen = np.stack([(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2], 1)
            spread = float(np.linalg.norm(cen - cen.mean(0), axis=1).mean() / sz) if len(bx) > 1 else np.nan
            pw = [iou(bx[i], bx[j:j + 1])[0] for i in range(len(bx)) for j in range(i + 1, len(bx))]
            ls = float(np.std(np.log(np.sqrt((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])) + 1e-6))) if len(bx) > 1 else np.nan
            rows.append((cs.mean(), (cs >= .05).sum(), spread, np.mean(pw) if pw else np.nan, ls, cs.std(), tp, sz))
        if n % 100 == 0: print(n, len(rows), flush=True)
    A = np.array(rows, float); np.save("b2_rows.npy", A)
    tp, fp = A[:, 6] == 1, A[:, 6] == 0
    print("anchors", len(A), "TP", tp.sum(), "FP", fp.sum())
    names = ["mean conf", "n firing", "centre spread (low=TP?)", "pairwise IoU", "size spread (low=TP?)", "conf std"]
    sign = [1, 1, -1, 1, -1, -1]
    for k, nm in enumerate(names):
        x = sign[k] * A[:, k]
        line = f"{nm:24s} AUC {auc(x[tp], x[fp]):.3f} |"
        for lo, hi in ((.05, .2), (.2, .35), (.35, .5), (.5, 1.01)):
            s = (A[:, 0] >= lo) & (A[:, 0] < hi)
            line += f" mc {lo}-{hi} (TP {int((s & tp).sum())}/FP {int((s & fp).sum())}) {auc(x[s & tp], x[s & fp]):.3f}"
        print(line)


if __name__ == "__main__":
    main()
