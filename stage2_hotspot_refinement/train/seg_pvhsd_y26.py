import hashlib, json, time
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

SRC = Path("/tmp/pvhsd2025")
DST = Path("/tmp/pvhsd2025_masked")
(DST / "images").mkdir(parents=True, exist_ok=True)
SEG_W = Path("/mnt/data/gemma4-hotspot/unified_y26s_seg_1024_best.pt")

def is_val(seq, frac=0.15):
    return int(hashlib.sha256(seq.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac

def clean_poly(xy, w, h):
    if len(xy) < 3: return None
    cnt = xy.reshape(-1, 1, 2).astype(np.float32)
    approx = cv2.approxPolyDP(cnt, 1.5, True).reshape(-1, 2)
    if len(approx) < 3: approx = xy
    if len(approx) > 60:
        approx = approx[np.linspace(0, len(approx) - 1, 60, dtype=int)]
    if cv2.contourArea(approx.astype(np.float32)) < 25.0: return None
    return [[round(float(np.clip(px, 0, w)), 1), round(float(np.clip(py, 0, h)), 1)] for px, py in approx]

imgs = sorted(list((SRC / "train/images").glob("*.JPG")) + list((SRC / "valid/images").glob("*.JPG")))
print(f"Total PV-HSD JPGs: {len(imgs)}", flush=True)

seg = YOLO(str(SEG_W))
t0 = time.time()
meta = {}
stats = dict(total=len(imgs), kept=0, skipped_aspect=0, skipped_nopanel=0, panels=0, pos_panels=0, val_imgs=0, val_pos=0, tr_imgs=0, tr_pos=0)

BS = 32
batch_paths, batch_imgs, batch_stems, batch_lbls = [], [], [], []

def flush_batch():
    if not batch_imgs: return
    results = seg.predict(batch_imgs, imgsz=1024, conf=0.45, iou=0.50, verbose=False)
    for stem, im, lbl_p, res in zip(batch_stems, batch_imgs, batch_lbls, results):
        h, w = im.shape[:2]
        polys = []
        if res.masks is not None:
            for xy in res.masks.xy:
                c = clean_poly(xy, w, h)
                if c is not None: polys.append(c)
        if len(polys) < 2:
            stats["skipped_nopanel"] += 1
            continue
        # Union mask to black out background (exact test format)
        umask = np.zeros((h, w), dtype=np.uint8)
        for p in polys:
            cv2.fillPoly(umask, [np.round(np.array(p, dtype=np.float32)).astype(np.int32)], 1)
        masked = im * umask[:, :, None]
        out_jpg = DST / "images" / f"{stem}.jpg"
        cv2.imwrite(str(out_jpg), masked, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Load YOLO hotspot centers
        centers = []
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cx, cy = float(parts[1]) * w, float(parts[2]) * h
                    centers.append((cx, cy))

        # Assign y=1 to any panel containing a hotspot center
        panel_recs = []
        n_pos = 0
        for p in polys:
            cnt = np.array(p, dtype=np.float32).reshape(-1, 1, 2)
            y = 0
            for cx, cy in centers:
                if cv2.pointPolygonTest(cnt, (cx, cy), False) >= 0:
                    y = 1; break
            panel_recs.append({"pts": p, "y": y})
            n_pos += y

        seq = stem.split("_")[0]
        sp = "val" if is_val(seq, 0.15) else "train"
        meta[stem] = {"split": sp, "seq": seq, "panels": panel_recs}
        stats["kept"] += 1
        stats["panels"] += len(panel_recs)
        stats["pos_panels"] += n_pos
        if sp == "val":
            stats["val_imgs"] += 1; stats["val_pos"] += n_pos
        else:
            stats["tr_imgs"] += 1; stats["tr_pos"] += n_pos

    batch_paths.clear(); batch_imgs.clear(); batch_stems.clear(); batch_lbls.clear()

for idx, p in enumerate(imgs, 1):
    im = cv2.imread(str(p))
    if im is None: continue
    h, w = im.shape[:2]
    ar = w / max(1, h)
    if not (1.15 <= ar <= 1.35):
        stats["skipped_aspect"] += 1
        continue
    if (h, w) != (512, 640):
        im = cv2.resize(im, (640, 512), interpolation=cv2.INTER_AREA)
    lbl_p = p.parent.parent / "labels" / f"{p.stem}.txt"
    batch_paths.append(p); batch_imgs.append(im); batch_stems.append(p.stem); batch_lbls.append(lbl_p)
    if len(batch_imgs) >= BS:
        flush_batch()
        if stats["kept"] % 500 < BS:
            print(f"  Processed {idx}/{len(imgs)} -> kept={stats['kept']}, panels={stats['panels']}, pos={stats['pos_panels']} ({time.time()-t0:.1f}s)", flush=True)
flush_batch()

(DST / "panels_meta.json").write_text(json.dumps(meta), encoding="utf-8")
print(f"DONE in {time.time()-t0:.1f}s | {json.dumps(stats)}", flush=True)
