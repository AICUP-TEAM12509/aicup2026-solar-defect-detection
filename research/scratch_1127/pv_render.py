"""WP55 phase 1 (GPT round 6, J): reproduce the detector failure on PV-HSD with LEGAL labels by re-rendering the raw DJI
thermal field (APP3, 640x512 uint16) with different display spans.  Same module polygons (split net on the original
JPEG), same masking, same detectors as wp27/pv_a2.  Modes:
  orig   : the DJI JPEG itself
  lin    : raw linear, frame p1 .. p99.9 -> palette 0..1       (sanity: our renderer ~ orig)
  mid    : module-pixel p1 -> .10, module p99 -> .97           (moderate clip)
  narrow : module-pixel p1 -> .20, module p95 -> .96           (heavy clip; the regime test colour frames sit in)
Rows: (img, mode, y, det_old, det_masked, top, core, drop, area).  Writes pv_render.npy"""
import struct, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path.append(str(Path(__file__).resolve().parent))
MODES = ("orig", "lin", "mid", "narrow")


def raw_field(b):
    i, out = 2, []
    while i < len(b) - 4 and b[i] == 0xFF:
        m = b[i + 1]
        if m == 0xDA: break
        L = struct.unpack(">H", b[i + 2:i + 4])[0]
        if m == 0xE3: out.append(b[i + 4:i + 2 + L])
        i += 2 + L
    a = b"".join(out)
    return np.frombuffer(a, "<u2").reshape(512, 640).astype(np.float32) if len(a) == 655360 else None


def render(raw, fg, mode, curve):
    if mode == "lin":
        lo, hi = np.percentile(raw, [1, 99.9]); v = (raw - lo) / max(hi - lo, 1)
    else:
        q = np.percentile(raw[fg], [1, 99] if mode == "mid" else [1, 95]); a, b = (.10, .97) if mode == "mid" else (.20, .96)
        v = a + (raw - q[0]) / max(q[1] - q[0], 1) * (b - a)
    idx = np.clip(np.round(np.clip(v, 0, 1) * 255), 0, 255).astype(int)
    rgb = np.clip(np.round(curve[idx]), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy()


def run():
    import torch
    from ultralytics import YOLO
    from aicup_solar import module_split as ms
    from aicup_solar.detector_fusion import associate_boxes
    from aicup_solar.pvhsd import normalise_ir_frame, predict_modules, modules_mask, yolo_records, module_labels
    from wp37_warm_module import temperature_index
    from pv_a2 import feats
    curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
    sp = ms.SplitNet(pretrained=False); st = torch.load("D:/aicup-solar/runs/wp7/split/IR-fold-1.pt", weights_only=True, map_location="cpu")
    sp.load_state_dict(st["model"] if "model" in st else st); sp = sp.cuda().eval()
    dets = [YOLO("D:/aicup-solar/runs/wp25/y11s/weights/best.pt"), YOLO("D:/aicup-solar/runs/wp28/y11s-masked/weights/best.pt")]
    files = [Path(l.strip()) for l in open("D:/aicup-solar/runs/wp25/val.txt", encoding="utf-8") if l.strip()]
    rows = []
    for n, fp in enumerate(files):
        b = fp.read_bytes(); raw = raw_field(b); rgb0 = normalise_ir_frame(ms.read_rgb(str(fp)))
        if raw is None or rgb0 is None or rgb0.shape[:2] != (512, 640): continue
        polys = predict_modules(rgb0, sp)
        if len(polys) < 2: continue
        mk = modules_mask((512, 640), polys); fg = mk > 0
        lab = module_labels(polys, [r["center"] for r in yolo_records((fp.parent.parent / "labels" / (fp.stem + ".txt")).read_text().splitlines(), 640, 512)])
        for mi, mode in enumerate(MODES):
            rgb = rgb0 if mode == "orig" else render(raw, fg, mode, curve)
            masked = rgb * mk[..., None]; bgr = np.ascontiguousarray(cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
            ds = [associate_boxes(polys, *(lambda r: (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))(d.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0)[0]))[0] for d in dets]
            T = temperature_index(bgr, curve).astype(np.float32); T[masked.max(2) <= 10] = 0
            for j, f in enumerate(feats(T, polys)):
                rows.append((n, mi, float(lab[j]), float(ds[0][j]), float(ds[1][j]), f[0], f[1], f[2], polys[j].area))
        if n % 100 == 0: print(n, len(rows), flush=True)
    np.save("pv_render.npy", np.array(rows, float))


def report():
    from sklearn.metrics import average_precision_score
    A = np.load("pv_render.npy"); img, mi, y, d0, d1, top, core, drop, area = A.T; y = y == 1
    for k, mode in enumerate(MODES):
        s = mi == k; det = (d0 + d1) / 2
        print(f"\n[{mode}] modules {s.sum()} pos {y[s].sum()} | top share {top[s].mean():.3f} prec(top) {y[s & (top == 1)].mean():.3f}")
        for nm, v in (("old", d0), ("masked", d1), ("mean", det)):
            p = s & (v >= .15); r = y[s & y] if False else None
            print(f"   {nm:6s} AP {average_precision_score(y[s], v[s]):.3f} | at .15: pred {p.sum():5d} prec {y[p].mean() if p.sum() else 0:.3f} recall {(p & y).sum() / y[s].sum():.3f} | per-frame pred {p.sum() / len(np.unique(img[s])):.2f}")
        t = s & (top == 1) & np.isfinite(drop)
        print(f"   drop in top: >=30 prec {y[t & (drop >= 30)].mean():.3f} (n {(t & (drop >= 30)).sum()}) | 20-30 {y[t & (drop >= 20) & (drop < 30)].mean():.3f} | <10 {y[t & (drop < 10)].mean():.3f}"
              f" | det<.15 & drop>=30: n {(t & (drop >= 30) & (det < .15)).sum()} prec {y[t & (drop >= 30) & (det < .15)].mean():.3f}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
