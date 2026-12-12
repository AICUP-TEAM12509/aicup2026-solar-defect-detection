"""WP55 SPEC dataset (wp55s): same as below, but every render is a STANDARD CAMERA AGC MODE applied to the FULL raw
frame before masking, with no parameter taken from test images:  plateau histogram equalisation (plateau U(2,10) x mean
bin, or none), or linear auto-range between frame percentiles U(0,1) .. U(99,100).  (agcstat.py shows full-frame HE alone
puts PV-HSD module pixels at p50 .68 / p95 .92, the regime test colour frames sit in.)
--- original phase-2 notes ---
WP55 phase 2 dataset: PV-HSD wp25 train split, module-masked, each frame rendered K times from the raw DJI field with a
random display span drawn from a FIXED external range (never fitted to test images):
    module-pixel p1 -> a ~ U(0, .35);  module-pixel q_hi ~ U(80, 99.9) -> b ~ U(.90, 1.0);  linear, clipped to the palette
plus the original DJI JPEG (masked).  JPEG quality ~ U(75, 95).  Labels: PV-HSD boxes unchanged; a box is dropped from a
render only when the hotspot is no longer visible in it (box max palette index - module median < 3 entries), and the
count is reported.  Val: wp25 val split, original + 'narrow' render (pv_render.render) for the module-level evaluation.
Writes D:/aicup-solar/runs/wp55/{images,labels}/..., train.txt, val.txt, pvhsd.yaml."""
import sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path.append(str(Path(__file__).resolve().parent))
OUT = Path("D:/aicup-solar/runs/wp55s"); K = 2


def he(raw, plateau):          # plateau histogram equalisation over the full frame (same as agcstat.py)
    lo, hi = raw.min(), raw.max(); nb = 1024
    h, e = np.histogram(raw, nb, (lo, hi + 1)); h = np.minimum(h, plateau * h.mean()) if plateau else h
    c = np.cumsum(h).astype(np.float64); c = (c - c[0]) / max(c[-1] - c[0], 1)
    return np.interp(raw, (e[:-1] + e[1:]) / 2, c)


def lin(raw, a, b):
    lo, hi = np.percentile(raw, [a, b]); return np.clip((raw - lo) / max(hi - lo, 1), 0, 1)



def agc_render(raw, rng, curve, quality, u=None):
    u = rng.uniform() if u is None else u
    v = he(raw, 0) if u < 1 / 3 else he(raw, rng.uniform(2, 10)) if u < 2 / 3 else lin(raw, rng.uniform(0, 1), rng.uniform(99, 100))
    idx = np.clip(np.round(np.clip(v, 0, 1) * 255), 0, 255).astype(int)
    rgb = np.clip(np.round(curve[idx]), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy(), idx


def main():
    import torch
    from aicup_solar import module_split as ms
    from aicup_solar.pvhsd import normalise_ir_frame, predict_modules, modules_mask, yolo_records
    from pv_render import raw_field
    curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
    sp = ms.SplitNet(pretrained=False); st = torch.load("D:/aicup-solar/runs/wp7/split/IR-fold-1.pt", weights_only=True, map_location="cpu")
    sp.load_state_dict(st["model"] if "model" in st else st); sp = sp.cuda().eval()
    rng = np.random.default_rng(55); lists = {"train": [], "val": []}; dropped = kept = 0
    for split in ("train", "val"):
        (OUT / split / "images").mkdir(parents=True, exist_ok=True); (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
        files = [Path(l.strip()) for l in open(f"D:/aicup-solar/runs/wp25/{split}.txt", encoding="utf-8") if l.strip()]
        for n, fp in enumerate(files):
            b = fp.read_bytes(); raw = raw_field(b); rgb0 = normalise_ir_frame(ms.read_rgb(str(fp)))
            if raw is None or rgb0 is None or rgb0.shape[:2] != (512, 640): continue
            polys = predict_modules(rgb0, sp)
            if len(polys) < 1: continue
            mk = modules_mask((512, 640), polys); fg = mk > 0
            lines = (fp.parent.parent / "labels" / (fp.stem + ".txt")).read_text().splitlines()
            recs = yolo_records(lines, 640, 512)
            variants = [("o", rgb0, None)]
            if split == "train":
                for k in range(K):
                    img, idx = agc_render(raw, rng, curve, rng.uniform(75, 95)); variants.append((f"r{k}", img, idx))
            else:
                variants.append(("h", agc_render(raw, None, curve, 90, u=0.0)[0], None))   # full-frame HE
            for tag, img, idx in variants:
                masked = img * mk[..., None]; name = f"{fp.stem}_{tag}"
                cv2.imwrite(str(OUT / split / "images" / f"{name}.jpg"), cv2.cvtColor(masked, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                keep = []
                for r in recs:
                    if idx is not None:
                        x0, y0, x1, y1 = [int(round(v)) for v in r["box"]]; x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, 640), min(y1, 512)
                        box = idx[y0:y1 + 1, x0:x1 + 1]; inside = fg[y0:y1 + 1, x0:x1 + 1]
                        w, h = x1 - x0 + 1, y1 - y0 + 1; X0, Y0, X1, Y1 = max(x0 - w, 0), max(y0 - h, 0), min(x1 + w, 640), min(y1 + h, 512)
                        ring = idx[Y0:Y1 + 1, X0:X1 + 1][fg[Y0:Y1 + 1, X0:X1 + 1]]   # box neighbourhood (3x box), module pixels only
                        if box.size and inside.any() and ring.size and box[inside].max() - np.median(ring) < 3: dropped += 1; continue
                    keep.append(r["line"]); kept += 1
                (OUT / split / "labels" / f"{name}.txt").write_text("\n".join(keep) + ("\n" if keep else ""))
                lists[split].append(str(OUT / split / "images" / f"{name}.jpg").replace("\\", "/"))
            if n % 500 == 0: print(split, n, len(lists[split]), "kept", kept, "dropped", dropped, flush=True)
    for s in lists: (OUT / f"{s}.txt").write_text("\n".join(lists[s]) + "\n")
    (OUT / "pvhsd.yaml").write_text(f"train: {OUT.as_posix()}/train.txt\nval: {OUT.as_posix()}/val.txt\nnc: 1\nnames: ['hot_spot']\n")
    print("done", {s: len(v) for s, v in lists.items()}, "boxes kept", kept, "dropped (invisible after render)", dropped)


if __name__ == "__main__":
    main()
