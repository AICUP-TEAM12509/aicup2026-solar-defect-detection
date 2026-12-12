"""WP56 dataset (GPT round 10): wp55s spec renders plus camera-motivated perturbations, all ranges fixed a priori (none from test):
  far   (p .3): raw area-downsampled by s ~ U(.5, .85), bilinear back to 640x512 (distance / spatial sampling, before the palette)
  view  (p .5): the AGC statistics come from a random sub-view, side U(.5, .8), and the mapping is applied to the full frame
  agc        : full HE / plateau HE U(2,10) / linear p U(0,1)-U(99,100), 1/3 each (as wp55s)
  dde   (p .5): v' = v + k (v - G_s * v), k ~ U(-.6, 1.0), s ~ U(1, 3) (detail enhancement / softening, before the palette)
  JPEG q ~ U(75, 95).  Train = wp25 train split, original DJI JPEG + K=2 renders, module-masked after rendering.
Labels: box kept only if its centre is inside the (5x5 dilated) module mask (as wp28 / fix_labels.py) and, in a render, still
visible (box max palette index - 3x-box ring median >= 3).  Val: reuse runs/wp55s/val (orig + full HE).  -> D:/aicup-solar/runs/wp56"""
import sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path.append(str(Path(__file__).resolve().parent))
OUT = Path("D:/aicup-solar/runs/wp56"); K = 2


def mapping(raw, stats, rng):
    u = rng.uniform()
    if u < 2 / 3:
        plateau = 0 if u < 1 / 3 else rng.uniform(2, 10); lo, hi = stats.min(), stats.max()
        h, e = np.histogram(stats, 1024, (lo, hi + 1)); h = np.minimum(h, plateau * h.mean()) if plateau else h
        c = np.cumsum(h).astype(np.float64); c = (c - c[0]) / max(c[-1] - c[0], 1); return np.interp(raw, (e[:-1] + e[1:]) / 2, c)
    lo, hi = np.percentile(stats, [rng.uniform(0, 1), rng.uniform(99, 100)]); return np.clip((raw - lo) / max(hi - lo, 1), 0, 1)


def render(raw, rng, curve):
    r = raw
    if rng.uniform() < .3:
        s = rng.uniform(.5, .85); r = cv2.resize(cv2.resize(raw, (int(640 * s), int(512 * s)), interpolation=cv2.INTER_AREA), (640, 512), interpolation=cv2.INTER_LINEAR)
    stats = r
    if rng.uniform() < .5:
        s = rng.uniform(.5, .8); h, w = int(512 * s), int(640 * s); y0, x0 = rng.integers(0, 512 - h + 1), rng.integers(0, 640 - w + 1); stats = r[y0:y0 + h, x0:x0 + w]
    v = mapping(r, stats, rng)
    if rng.uniform() < .5:
        k, sg = rng.uniform(-.6, 1.0), rng.uniform(1, 3); v = v + k * (v - cv2.GaussianBlur(v.astype(np.float32), (0, 0), sg))
    idx = np.clip(np.round(np.clip(v, 0, 1) * 255), 0, 255).astype(int); rgb = np.clip(np.round(curve[idx]), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(75, 95))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy(), idx


def main():
    import torch
    from aicup_solar import module_split as ms
    from aicup_solar.pvhsd import normalise_ir_frame, predict_modules, modules_mask, yolo_records
    from pv_render import raw_field
    curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
    sp = ms.SplitNet(pretrained=False); st = torch.load("D:/aicup-solar/runs/wp7/split/IR-fold-1.pt", weights_only=True, map_location="cpu")
    sp.load_state_dict(st["model"] if "model" in st else st); sp = sp.cuda().eval()
    rng = np.random.default_rng(56); lst = []; kept = out_mask = invis = 0
    (OUT / "train" / "images").mkdir(parents=True, exist_ok=False); (OUT / "train" / "labels").mkdir(parents=True)
    files = [Path(l.strip()) for l in open("D:/aicup-solar/runs/wp25/train.txt", encoding="utf-8") if l.strip()]
    for n, fp in enumerate(files):
        b = fp.read_bytes(); raw = raw_field(b); rgb0 = normalise_ir_frame(ms.read_rgb(str(fp)))
        if raw is None or rgb0 is None or rgb0.shape[:2] != (512, 640): continue
        polys = predict_modules(rgb0, sp)
        if len(polys) < 1: continue
        mk = modules_mask((512, 640), polys); fg = mk > 0; inside = cv2.dilate(mk.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        recs = yolo_records((fp.parent.parent / "labels" / (fp.stem + ".txt")).read_text().splitlines(), 640, 512)
        variants = [("o", rgb0, None)] + [(f"r{k}", *render(raw, rng, curve)) for k in range(K)]
        for tag, img, idx in variants:
            name = f"{fp.stem}_{tag}"
            cv2.imwrite(str(OUT / "train" / "images" / f"{name}.jpg"), cv2.cvtColor(img * mk[..., None], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            keep = []
            for r in recs:
                cx, cy = r["center"]
                if not inside[min(max(int(cy), 0), 511), min(max(int(cx), 0), 639)]: out_mask += 1; continue
                if idx is not None:
                    x0, y0, x1, y1 = [int(round(v)) for v in r["box"]]; x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, 640), min(y1, 512)
                    box = idx[y0:y1 + 1, x0:x1 + 1]; ins = fg[y0:y1 + 1, x0:x1 + 1]
                    w, h = x1 - x0 + 1, y1 - y0 + 1; X0, Y0, X1, Y1 = max(x0 - w, 0), max(y0 - h, 0), min(x1 + w, 640), min(y1 + h, 512)
                    ring = idx[Y0:Y1 + 1, X0:X1 + 1][fg[Y0:Y1 + 1, X0:X1 + 1]]
                    if box.size and ins.any() and ring.size and box[ins].max() - np.median(ring) < 3: invis += 1; continue
                keep.append(r["line"]); kept += 1
            (OUT / "train" / "labels" / f"{name}.txt").write_text("\n".join(keep) + ("\n" if keep else ""))
            lst.append(str(OUT / "train" / "images" / f"{name}.jpg").replace("\\", "/"))
        if n % 500 == 0: print(n, len(lst), "kept", kept, "outside mask", out_mask, "invisible", invis, flush=True)
    (OUT / "train.txt").write_text("\n".join(lst) + "\n")
    (OUT / "pvhsd.yaml").write_text(f"train: {OUT.as_posix()}/train.txt\nval: D:/aicup-solar/runs/wp55s/val.txt\nnc: 1\nnames: ['hot_spot']\n")
    print("done train", len(lst), "kept", kept, "outside mask", out_mask, "invisible", invis)


if __name__ == "__main__":
    main()
