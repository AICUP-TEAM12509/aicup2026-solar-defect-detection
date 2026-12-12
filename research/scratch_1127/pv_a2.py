"""Independent check of the gdp / g2s local-source features on the PV-HSD sequence-held-out val split (runs/wp25/val.txt;
no detector trained on it).  Same module pipeline as wp27 (our IR splitter, black outside modules), same temperature index
(test ironbow curve), same 98% rule and the same features as a2grad.py:
  top   : module (eroded 3x3) contains a pixel >= .98 * frame p99.9 of T
  core  : largest connected hot component (pixels >= .98 fmax) inside the module, px
  drop  : median T of unsaturated module pixels 1-3 px from the core minus 6-10 px
  pdrop : GPT round 5 direction-paired drop (16 sectors, sector kept if both rings have >= 2 px; median over sectors)
  ppos  : share of kept sectors with positive drop;  nsec: kept sectors
label = PV-HSD hot_spot centre inside module*0.9; det = mean of old y11s and masked y11s (associate_boxes).
Then: inside the detector-miss pool (det < .15) & top, AUC / precision by drop and core bins.  Writes pv_a2.npz."""
import sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))


def feats(T, polys):
    fmax = float(np.percentile(T[T > 0], 99.9)) if (T > 0).any() else 0.
    hotpix = T >= .98 * fmax; out = []
    for p in polys:
        m = np.zeros(T.shape, np.uint8); cv2.fillPoly(m, [np.round(np.asarray(p.exterior.coords)).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool); h = m & hotpix
        if fmax <= 0 or h.sum() == 0: out.append((0, np.nan, np.nan, np.nan, np.nan, 0)); continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(h.astype(np.uint8), 8)
        j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); core = lab == j
        ys, xs = np.nonzero(core); cy, cx = ys.mean(), xs.mean(); r = int(max(10, 3 * np.sqrt(core.sum())))
        y0, y1, x0, x1 = max(0, int(cy) - r), min(T.shape[0], int(cy) + r + 1), max(0, int(cx) - r), min(T.shape[1], int(cx) + r + 1)
        cw = core[y0:y1, x0:x1]; mw = m[y0:y1, x0:x1]; Tw = T[y0:y1, x0:x1].astype(np.float32); hw = hotpix[y0:y1, x0:x1]
        d = cv2.distanceTransform((~cw).astype(np.uint8), cv2.DIST_L2, 3)
        use = mw & ~hw & (Tw > 0) & (d <= r)
        r13, r610 = use & (d <= 3), use & (d >= 6) & (d <= 10)
        drop = float(np.median(Tw[r13]) - np.median(Tw[r610])) if r13.any() and r610.any() else np.nan
        yy, xx = np.mgrid[y0:y1, x0:x1]; ang = np.floor((np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi) * 16).astype(int) % 16
        ds = [float(np.median(Tw[r13 & (ang == a)]) - np.median(Tw[r610 & (ang == a)])) for a in range(16)
              if (r13 & (ang == a)).sum() >= 2 and (r610 & (ang == a)).sum() >= 2]
        out.append((1, float(core.sum()), drop, float(np.median(ds)) if ds else np.nan, float(np.mean(np.array(ds) > 0)) if ds else np.nan, len(ds)))
    return out


def run():
    import torch
    from ultralytics import YOLO
    from aicup_solar import module_split as ms
    from aicup_solar.detector_fusion import associate_boxes
    from aicup_solar.pvhsd import normalise_ir_frame, predict_modules, modules_mask, yolo_records, module_labels
    from wp37_warm_module import temperature_index
    curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
    sp = ms.SplitNet(pretrained=False); st = torch.load("D:/aicup-solar/runs/wp7/split/IR-fold-1.pt", weights_only=True, map_location="cpu")
    sp.load_state_dict(st["model"] if "model" in st else st); sp = sp.cuda().eval()
    dets = [YOLO("D:/aicup-solar/runs/wp25/y11s/weights/best.pt"), YOLO("D:/aicup-solar/runs/wp28/y11s-masked/weights/best.pt")]
    files = [Path(l.strip()) for l in open("D:/aicup-solar/runs/wp25/val.txt", encoding="utf-8") if l.strip()]
    rows = []
    for n, fp in enumerate(files):
        rgb = normalise_ir_frame(ms.read_rgb(str(fp)))
        if rgb is None: continue
        Hh, Ww = rgb.shape[:2]; polys = predict_modules(rgb, sp)
        if len(polys) < 2: continue
        masked = rgb * modules_mask((Hh, Ww), polys)[..., None]
        bgr = np.ascontiguousarray(cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
        ds = [associate_boxes(polys, *(lambda r: (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))(d.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0)[0]))[0] for d in dets]
        lab = module_labels(polys, [r["center"] for r in yolo_records((fp.parent.parent / "labels" / (fp.stem + ".txt")).read_text().splitlines(), Ww, Hh)])
        T = temperature_index(bgr, curve).astype(np.float32); T[masked.max(2) <= 10] = 0
        for j, f in enumerate(feats(T, polys)):
            rows.append((n, float(lab[j]), float(np.mean([d[j] for d in ds])), *f, polys[j].area))
        if n % 100 == 0: print(n, len(rows), flush=True)
    np.save("pv_a2.npy", np.array(rows, float))


def report():
    from sklearn.metrics import roc_auc_score, average_precision_score
    A = np.load("pv_a2.npy"); img, y, det, top, core, drop, pdrop, ppos, nsec, area = A.T; y = y == 1; top = top == 1
    print("modules", len(A), "pos", y.sum(), "| top share", top.mean().round(3), "pos in top", (y & top).sum(), "| precision top", y[top].mean().round(3), "non-top", y[~top].mean().round(4))
    for nm, pool in (("top", top), ("top & det<.15", top & (det < .15)), ("top & det>=.15", top & (det >= .15))):
        ok = pool & np.isfinite(drop); yy = y[ok]
        print(f"\n{nm}: n {pool.sum()} pos {y[pool].sum()} base {y[pool].mean():.3f}")
        if yy.sum() < 3 or (~yy).sum() < 3: continue
        for fn, v in (("drop", drop), ("pdrop", pdrop), ("-core", -core), ("ppos", ppos), ("det", det)):
            k = ok & np.isfinite(v); print(f"   AUC {fn:6s} {roc_auc_score(y[k], v[k]):.3f}  AP {average_precision_score(y[k], v[k]):.3f}")
        k = ok
        for lo, hi in ((30, 999), (20, 30), (15, 20), (10, 15), (0, 10), (-999, 0)):
            b = k & (drop >= lo) & (drop < hi); s, l = b & (core <= 30), b & (core > 30)
            print(f"   drop [{lo},{hi}): n {b.sum():5d} prec {y[b].mean() if b.sum() else 0:.3f} | core<=30 n {s.sum():5d} prec {y[s].mean() if s.sum() else 0:.3f} | core>30 n {l.sum():5d} prec {y[l].mean() if l.sum() else 0:.3f}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
