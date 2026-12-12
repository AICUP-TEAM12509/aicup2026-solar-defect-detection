"""WP56 stress test (GPT round 10): the trained WP55 (agc) vs old wp28 on PV-HSD val (runs/wp25/val.txt) under camera-motivated
render perturbations of the FULL raw frame (all parameters fixed a priori, none from test images):
  he       full-frame HE (reference, = eval55)
  soft     HE then DDE-like softening   v' = v + k (v - G_s * v), k = -.6, s = 2   (before the palette)
  sharp    HE then DDE-like sharpening  k = +1.0, s = 2
  far      raw area-downsampled x0.5 then bilinear back to 640x512, then HE (distance / spatial sampling)
  sub      HE mapping computed from a random sub-view (50-80% side, seeded per frame) and applied to the whole frame (field of view)
Module polygons from the split net on the original JPEG.  run -> eval56.npz ; report -> AP, R@FPR1%, top-gated add pool (3-fold)."""
import sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path.append(str(Path(__file__).resolve().parent))
RENDERS = ("he", "soft", "sharp", "far", "sub")


def values(raw, r, rng):
    from wp55s_build import he
    if r == "far":
        small = cv2.resize(raw, (320, 256), interpolation=cv2.INTER_AREA); return he(cv2.resize(small, (640, 512), interpolation=cv2.INTER_LINEAR), 0)
    if r == "sub":
        s = rng.uniform(.5, .8); h, w = int(512 * s), int(640 * s); y0, x0 = rng.integers(0, 512 - h + 1), rng.integers(0, 640 - w + 1)
        crop = raw[y0:y0 + h, x0:x0 + w]; lo, hi = crop.min(), crop.max(); hist, e = np.histogram(crop, 1024, (lo, hi + 1))
        c = np.cumsum(hist).astype(np.float64); c = (c - c[0]) / max(c[-1] - c[0], 1); return np.interp(raw, (e[:-1] + e[1:]) / 2, c)
    v = he(raw, 0)
    if r in ("soft", "sharp"):
        k = -.6 if r == "soft" else 1.0; v = v + k * (v - cv2.GaussianBlur(v.astype(np.float32), (0, 0), 2))
    return v


def run(models):
    import torch
    from ultralytics import YOLO
    from aicup_solar import module_split as ms
    from aicup_solar.detector_fusion import associate_boxes
    from aicup_solar.pvhsd import normalise_ir_frame, predict_modules, modules_mask, yolo_records, module_labels
    from pv_render import raw_field
    from wp37_warm_module import temperature_index
    from pv_a2 import feats
    curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
    sp = ms.SplitNet(pretrained=False); st = torch.load("D:/aicup-solar/runs/wp7/split/IR-fold-1.pt", weights_only=True, map_location="cpu")
    sp.load_state_dict(st["model"] if "model" in st else st); sp = sp.cuda().eval()
    M = {t: YOLO(w) for t, w in models}
    files = [Path(l.strip()) for l in open("D:/aicup-solar/runs/wp25/val.txt", encoding="utf-8") if l.strip()]
    meta, det, ft = [], {t: {r: [] for r in RENDERS} for t in M}, {r: [] for r in RENDERS}
    for n, fp in enumerate(files):
        b = fp.read_bytes(); raw = raw_field(b); rgb0 = normalise_ir_frame(ms.read_rgb(str(fp)))
        if raw is None or rgb0 is None or rgb0.shape[:2] != (512, 640): continue
        polys = predict_modules(rgb0, sp)
        if len(polys) < 2: continue
        mk = modules_mask((512, 640), polys); rng = np.random.default_rng(1000 + n)
        lab = module_labels(polys, [r["center"] for r in yolo_records((fp.parent.parent / "labels" / (fp.stem + ".txt")).read_text().splitlines(), 640, 512)])
        for r in RENDERS:
            v = values(raw, r, rng); idx = np.clip(np.round(np.clip(v, 0, 1) * 255), 0, 255).astype(int); rgb = np.clip(np.round(curve[idx]), 0, 255).astype(np.uint8)
            ok, enc = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); rgb = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
            masked = rgb * mk[..., None]; bgr = np.ascontiguousarray(cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
            T = temperature_index(bgr, curve).astype(np.float32); T[masked.max(2) <= 10] = 0
            ft[r].extend((f[0], f[1], f[2]) for f in feats(T, polys))
            for t, m in M.items():
                res = m.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0)[0]
                det[t][r].extend(associate_boxes(polys, res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())[0].tolist())
        meta.extend((n, j, float(lab[j]), fp.stem.split("_")[0]) for j in range(len(polys)))
        if n % 100 == 0: print(n, len(meta), flush=True)
    seq = np.array([m[3] for m in meta]); A = np.array([m[:3] for m in meta], float)
    np.savez("eval56.npz", meta=A, seq=seq, **{f"{t}__{r}": np.array(det[t][r]) for t in det for r in RENDERS}, **{f"feat__{r}": np.array(ft[r], float) for r in RENDERS})


def report():
    from sklearn.metrics import average_precision_score
    Z = np.load("eval56.npz"); y = Z["meta"][:, 2] == 1; seq = Z["seq"]
    folds = np.array_split(np.random.default_rng(0).permutation(np.unique(seq)), 3)
    def rec1(s): t = np.sort(s[~y])[::-1][int(.01 * (~y).sum())]; return (s[y] > t).mean()
    def f1(p): tp = (p & y).sum(); return 2 * tp / max(2 * tp + (p & ~y).sum() + (~p & y).sum(), 1)
    tags = sorted({k.split("__")[0] for k in Z.files if "__" in k} - {"old", "feat"})
    print(f"modules {len(y)} pos {y.sum()} sequences {len(np.unique(seq))}")
    for r in RENDERS:
        F = Z[f"feat__{r}"]; top = F[:, 0] == 1; rule = top & (np.nan_to_num(F[:, 2], nan=-99) >= 30)
        old = Z[f"old__{r}"]; A = ((old >= .15) & top) | rule
        for tag in tags:
            new = Z[f"{tag}__{r}"]; B = A.copy(); taus = []
            for f in folds:
                te = np.isin(seq, f); cal = ~te; best = None
                for tau in (.15, .2, .25, .3, .4, .5, .6):
                    s = cal & ~A & top & (old < .15) & (new >= tau)
                    if s.sum() >= 20 and y[s].mean() >= .40: best = tau; break
                taus.append(best)
                if best is not None: B |= te & top & (old < .15) & (new >= best)
            a = B & ~A
            print(f"[{r:5s}] {tag:4s} AP old {average_precision_score(y, old):.3f} new {average_precision_score(y, new):.3f} | R@FPR1% old {rec1(old):.3f} new {rec1(new):.3f}"
                  f" | gated adds taus {taus} n {a.sum()} prec {y[a].mean() if a.sum() else 0:.2f} | F1 A {f1(A):.3f} -> B {f1(B):.3f}")

if __name__ == "__main__":
    if sys.argv[1] == "run": run([a.split("=", 1) for a in sys.argv[2:]])
    else: report()
