"""WP55 evaluation on the PV-HSD sequence-held-out val (runs/wp25/val.txt) under several FIXED renders of the full raw frame
(orig DJI JPEG, full-frame HE, plateau HE x5, linear p1-p99), module-masked afterwards.  Models given on the command line
(tag=weights).  Module polygons from the split net on the original JPEG (same as wp27 / pv_a2).
  run    : eval55.npz rows (frame, module, y) + det[model][render]
  report : AP, recall at FPR 1% / 2%, P/R at .15, per-frame predictions, and the GPT add-pool metric: among modules the
           OLD masked detector scores < .15, precision / count of those the new model scores >= tau (3-fold by sequence)."""
import sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path.append(str(Path(__file__).resolve().parent))
RENDERS = ("orig", "he", "phe5", "lin")


def run(models):
    import torch
    from ultralytics import YOLO
    from aicup_solar import module_split as ms
    from aicup_solar.detector_fusion import associate_boxes
    from aicup_solar.pvhsd import normalise_ir_frame, predict_modules, modules_mask, yolo_records, module_labels
    from pv_render import raw_field
    from wp55s_build import he, lin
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
        mk = modules_mask((512, 640), polys)
        lab = module_labels(polys, [r["center"] for r in yolo_records((fp.parent.parent / "labels" / (fp.stem + ".txt")).read_text().splitlines(), 640, 512)])
        imgs = {"orig": rgb0}
        for r, v in (("he", he(raw, 0)), ("phe5", he(raw, 5)), ("lin", lin(raw, 1, 99))):
            idx = np.clip(np.round(np.clip(v, 0, 1) * 255), 0, 255).astype(int); rgb = np.clip(np.round(curve[idx]), 0, 255).astype(np.uint8)
            ok, enc = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); imgs[r] = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
        for r, rgb in imgs.items():
            masked = rgb * mk[..., None]; bgr = np.ascontiguousarray(cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
            T = temperature_index(bgr, curve).astype(np.float32); T[masked.max(2) <= 10] = 0
            ft[r].extend((f[0], f[1], f[2]) for f in feats(T, polys))   # top, core, drop on THIS render (gdc rule inputs)
            for t, m in M.items():
                res = m.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0)[0]
                det[t][r].extend(associate_boxes(polys, res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())[0].tolist())
        meta.extend((n, j, float(lab[j]), fp.stem.split("_")[0]) for j in range(len(polys)))
        if n % 100 == 0: print(n, len(meta), flush=True)
    seq = np.array([m[3] for m in meta]); A = np.array([m[:3] for m in meta], float)
    np.savez("eval55.npz", meta=A, seq=seq, **{f"{t}__{r}": np.array(det[t][r]) for t in det for r in RENDERS}, **{f"feat__{r}": np.array(ft[r], float) for r in RENDERS})


def report():
    from sklearn.metrics import average_precision_score
    Z = np.load("eval55.npz"); A = Z["meta"]; y = A[:, 2] == 1; seq = Z["seq"]; fr = A[:, 0]
    tags = sorted({k.split("__")[0] for k in Z.files if "__" in k and not k.startswith("feat__")}); nfr = len(np.unique(fr))
    def rec_at_fpr(s, f):
        t = np.sort(s[~y])[::-1][int(f * (~y).sum())]; return (s[y] > t).mean()
    print(f"modules {len(y)} pos {y.sum()} frames {nfr} sequences {len(np.unique(seq))}")
    for r in RENDERS:
        print(f"\n[{r}]")
        for t in tags:
            s = Z[f"{t}__{r}"]; p = s >= .15
            print(f"  {t:10s} AP {average_precision_score(y, s):.3f} | R@FPR1% {rec_at_fpr(s, .01):.3f} R@FPR2% {rec_at_fpr(s, .02):.3f} | @.15 P {y[p].mean() if p.sum() else 0:.3f} R {(p & y).sum() / y.sum():.3f} pred/frame {p.sum() / nfr:.2f}")
    old = "old" if "old" in tags else tags[0]
    us = np.unique(seq); rng = np.random.default_rng(0); folds = np.array_split(rng.permutation(us), 3)
    for t in tags:
        if t == old: continue
        print(f"\nadd-pool {t} vs {old} (modules old<.15 on the same render; tau per fold from the other 2 folds, target precision >= .40):")
        for r in RENDERS:
            base, new = Z[f"{old}__{r}"], Z[f"{t}__{r}"]; miss = base < .15; tp = fp = 0; taus = []
            for f in folds:
                te = np.isin(seq, f); cal = ~te & miss; best = None
                for tau in (.15, .2, .25, .3, .4, .5, .6):
                    s = cal & (new >= tau)
                    if s.sum() >= 5 and y[s].mean() >= .40: best = tau; break
                taus.append(best)
                if best is None: continue
                s = te & miss & (new >= best); tp += (s & y).sum(); fp += (s & ~y).sum()
            print(f"  [{r:4s}] taus {taus} | audit adds {tp + fp} TP {tp} prec {tp / max(tp + fp, 1):.3f} | miss-pool positives {(miss & y).sum()}")

    # GPT round 9: full-pipeline comparison on the same render. A = gdc-like (old >= .15 OR top & drop >= 30);
    # B = A + new >= tau_B (add expert, tau_B per fold: first tau with calibration add precision >= .40 and >= 20 adds);
    # C = new >= tau_C (per fold, best calibration F1) OR top & drop >= 30 (new detector replaces old, independent rule kept)
    if not any(k.startswith("feat__") for k in Z.files): return
    def f1(pred): tp = (pred & y).sum(); return 2 * tp / max(2 * tp + (pred & ~y).sum() + (~pred & y).sum(), 1), tp, (pred & ~y).sum()
    for t in tags:
        if t == old: continue
        print(f"\npipelines {t} vs {old} (module-level hotspot F1 on PV-HSD val; rule = top & drop >= 30 on the same render):")
        for r in RENDERS:
            F = Z[f"feat__{r}"]; rule = (F[:, 0] == 1) & (np.nan_to_num(F[:, 2], nan=-99) >= 30)
            base, new = Z[f"{old}__{r}"], Z[f"{t}__{r}"]; A = (base >= .15) | rule
            B = A.copy(); C = rule.copy(); tb, tc = [], []
            for f in folds:
                te = np.isin(seq, f); cal = ~te; best = None
                for tau in (.15, .2, .25, .3, .4, .5, .6):
                    s = cal & ~A & (new >= tau)
                    if s.sum() >= 20 and y[s].mean() >= .40: best = tau; break
                tb.append(best)
                if best is not None: B |= te & (new >= best)
                bestc, bf = .15, -1
                for tau in (.05, .1, .15, .2, .25, .3, .4, .5):
                    pr = ((new >= tau) | rule)[cal]; yy = y[cal]; tp = (pr & yy).sum(); v = 2 * tp / max(2 * tp + (pr & ~yy).sum() + (~pr & yy).sum(), 1)
                    if v > bf: bf, bestc = v, tau
                tc.append(bestc); C |= te & (new >= bestc)
            addB = B & ~A
            print(f"  [{r:4s}] A F1 {f1(A)[0]:.3f} (TP {f1(A)[1]} FP {f1(A)[2]}) | B F1 {f1(B)[0]:.3f} taus {tb} adds {addB.sum()} TP {(addB & y).sum()} seqs(TP) {len(np.unique(seq[addB & y]))}"
                  f" | C F1 {f1(C)[0]:.3f} (TP {f1(C)[1]} FP {f1(C)[2]}) taus {tc} | rule-only modules {rule.sum()} prec {y[rule].mean() if rule.sum() else 0:.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "run": run([a.split("=", 1) for a in sys.argv[2:]])
    else: report()
