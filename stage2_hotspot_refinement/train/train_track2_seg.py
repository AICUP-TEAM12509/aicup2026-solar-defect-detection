import argparse
import csv
import json
import os
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

TRAIN_ROOT = Path("/mnt/data/資料集/9_16_train_set/train")
TEST_ROOT = Path("/mnt/data/資料集/9_30_test_set/test")
GROUPS_CSV = Path("/mnt/data/資料集/SolarDefectDataset_supplement/train_groups.csv")
FOLD0 = {"G04", "G05", "G06", "G08", "G09"}
BEST_DIR = Path("/mnt/data/gemma4-hotspot/goal_best")
WORK_ROOT = Path("/tmp/track2_seg")
GDL_DEL195 = Path("/tmp/goal_work/gdl_del195.json")
OUT_REPORT = Path("/mnt/data/gemma4-hotspot/track2_seg_report.json")


def load_groups():
    return {r["frame_id"]: r["group"] for r in csv.DictReader(GROUPS_CSV.open(encoding="utf-8"))}


def parse_labelme_polys(lbl_path, allowed_labels):
    d = json.loads(lbl_path.read_text(encoding="utf-8"))
    out = []
    for s in d.get("shapes", []):
        lb = s.get("label")
        if lb not in allowed_labels:
            continue
        pts = np.asarray(s.get("points", []), dtype=np.float32)
        if len(pts) == 2:
            x1, y1 = pts[0]
            x2, y2 = pts[1]
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        if len(pts) < 3:
            continue
        out.append((lb, pts))
    return out


def prepare_eo_dataset():
    ds_dir = WORK_ROOT / "eo_data"
    yaml_p = ds_dir / "data.yaml"
    if yaml_p.exists():
        return yaml_p
    for sp in ["train", "val"]:
        (ds_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
    groups = load_groups()
    cls_map = {"solar_panel": 0, "crack": 1}
    n_tr, n_va, n_cr_tr, n_cr_va = 0, 0, 0, 0
    for fid, g in sorted(groups.items()):
        sp = "val" if g in FOLD0 else "train"
        img_p = TRAIN_ROOT / "EO" / "image" / f"{fid}.jpg"
        lbl_p = TRAIN_ROOT / "EO" / "label" / f"{fid}.json"
        if not img_p.exists() or not lbl_p.exists():
            continue
        im = cv2.imread(str(img_p))
        H, W = im.shape[:2]
        objs = parse_labelme_polys(lbl_p, set(cls_map.keys()))
        lines = []
        has_crack = False
        for lb, pts in objs:
            if lb == "crack":
                has_crack = True
            p = pts.copy()
            p[:, 0] = np.clip(p[:, 0] / float(W), 0.0, 1.0)
            p[:, 1] = np.clip(p[:, 1] / float(H), 0.0, 1.0)
            lines.append(f"{cls_map[lb]} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in p))
        txt = "\n".join(lines)
        # Standard entry
        dst_i = ds_dir / "images" / sp / f"{fid}.jpg"
        if not dst_i.exists():
            os.symlink(img_p, dst_i)
        (ds_dir / "labels" / sp / f"{fid}.txt").write_text(txt, encoding="utf-8")
        if sp == "train":
            n_tr += 1
            if has_crack:
                n_cr_tr += 1
                # Oversample crack-containing frames 2x strictly inside train split
                dst_i2 = ds_dir / "images" / sp / f"{fid}_dup1.jpg"
                if not dst_i2.exists():
                    os.symlink(img_p, dst_i2)
                (ds_dir / "labels" / sp / f"{fid}_dup1.txt").write_text(txt, encoding="utf-8")
                n_tr += 1
        else:
            n_va += 1
            if has_crack:
                n_cr_va += 1
    yaml_p.write_text(
        f"path: {ds_dir}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: crack\n",
        encoding="utf-8",
    )
    print(f"Prepared EO seg dataset: train={n_tr} (crack_imgs={n_cr_tr}), val={n_va} (crack_imgs={n_cr_va})", flush=True)
    return yaml_p


def prepare_ir_dataset():
    ds_dir = WORK_ROOT / "ir_data"
    yaml_p = ds_dir / "data.yaml"
    if yaml_p.exists():
        return yaml_p
    for sp in ["train", "val"]:
        (ds_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
    groups = load_groups()
    rng = random.Random(42)
    cmaps = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_PLASMA, cv2.COLORMAP_JET, cv2.COLORMAP_TURBO]
    n_tr, n_va = 0, 0
    for fid, g in sorted(groups.items()):
        sp = "val" if g in FOLD0 else "train"
        img_p = TRAIN_ROOT / "IR" / "image" / f"{fid}.jpg"
        lbl_p = TRAIN_ROOT / "IR" / "label" / f"{fid}.json"
        if not img_p.exists() or not lbl_p.exists():
            continue
        im = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        H, W = im.shape[:2]
        objs = parse_labelme_polys(lbl_p, {"solar_panel", "hotspot"})
        lines = []
        for _, pts in objs:
            p = pts.copy()
            p[:, 0] = np.clip(p[:, 0] / float(W), 0.0, 1.0)
            p[:, 1] = np.clip(p[:, 1] / float(H), 0.0, 1.0)
            lines.append("0 " + " ".join(f"{x:.6f} {y:.6f}" for x, y in p))
        txt = "\n".join(lines)
        dst_i = ds_dir / "images" / sp / f"{fid}.jpg"
        if not dst_i.exists():
            os.symlink(img_p, dst_i)
        (ds_dir / "labels" / sp / f"{fid}.txt").write_text(txt, encoding="utf-8")
        if sp == "train":
            n_tr += 1
            # Add INFERNO pseudo-color twin so IR seg generalizes seamlessly to 200 color IR test imgs
            cm = cv2.COLORMAP_INFERNO if rng.random() < 0.7 else rng.choice(cmaps)
            bgr = cv2.applyColorMap(im, cm)
            cv2.imwrite(str(ds_dir / "images" / sp / f"{fid}_col.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            (ds_dir / "labels" / sp / f"{fid}_col.txt").write_text(txt, encoding="utf-8")
            n_tr += 1
        else:
            n_va += 1
    yaml_p.write_text(
        f"path: {ds_dir}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n",
        encoding="utf-8",
    )
    print(f"Prepared IR seg dataset: train={n_tr} (gray+colorized), val={n_va}", flush=True)
    return yaml_p


def poly_iou_matrix(pred_polys, gt_polys, H, W):
    if not pred_polys or not gt_polys:
        return np.zeros((len(pred_polys), len(gt_polys)), dtype=np.float32)
    # Fast bbox prefilter + exact local raster IoU
    p_boxes = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in pred_polys], dtype=np.float32)
    g_boxes = np.array([[g[:, 0].min(), g[:, 1].min(), g[:, 0].max(), g[:, 1].max()] for g in gt_polys], dtype=np.float32)
    mat = np.zeros((len(pred_polys), len(gt_polys)), dtype=np.float32)
    for i, (pb, pp) in enumerate(zip(p_boxes, pred_polys)):
        for j, (gb, gp) in enumerate(zip(g_boxes, gt_polys)):
            ix1 = max(pb[0], gb[0]); iy1 = max(pb[1], gb[1])
            ix2 = min(pb[2], gb[2]); iy2 = min(pb[3], gb[3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            ux1 = max(0, int(np.floor(min(pb[0], gb[0]))))
            uy1 = max(0, int(np.floor(min(pb[1], gb[1]))))
            ux2 = min(W, int(np.ceil(max(pb[2], gb[2]))) + 1)
            uy2 = min(H, int(np.ceil(max(pb[3], gb[3]))) + 1)
            if ux2 <= ux1 or uy2 <= uy1:
                continue
            m1 = np.zeros((uy2 - uy1, ux2 - ux1), dtype=np.uint8)
            m2 = np.zeros((uy2 - uy1, ux2 - ux1), dtype=np.uint8)
            cv2.fillPoly(m1, [np.round(pp - np.array([[ux1, uy1]], dtype=np.float32)).astype(np.int32)], 1)
            cv2.fillPoly(m2, [np.round(gp - np.array([[ux1, uy1]], dtype=np.float32)).astype(np.int32)], 1)
            inter = int(np.logical_and(m1, m2).sum())
            if inter == 0:
                continue
            union = int(np.logical_or(m1, m2).sum())
            mat[i, j] = inter / float(max(union, 1))
    return mat


def simplify_poly(pts, eps_ratio=0.015):
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) <= 4:
        return pts
    peri = cv2.arcLength(pts.reshape(-1, 1, 2), True)
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps_ratio * peri, True).reshape(-1, 2)
    return approx if len(approx) >= 3 else pts


def eval_tiou_eo(model_path, imgsz=1280, conf_sp=0.25, conf_cr=0.25):
    model = YOLO(str(model_path))
    groups = load_groups()
    val_fids = sorted([fid for fid, g in groups.items() if g in FOLD0])
    stats = {c: {"S": 0.0, "P": 0, "G": 0, "TP": 0} for c in ("solar_panel", "crack")}
    for fid in val_fids:
        img_p = TRAIN_ROOT / "EO" / "image" / f"{fid}.jpg"
        lbl_p = TRAIN_ROOT / "EO" / "label" / f"{fid}.json"
        im = cv2.imread(str(img_p))
        H, W = im.shape[:2]
        gt_objs = parse_labelme_polys(lbl_p, {"solar_panel", "crack"})
        gt_by_c = {"solar_panel": [], "crack": []}
        for lb, pts in gt_objs:
            gt_by_c[lb].append(pts)
        res = model.predict(str(img_p), imgsz=imgsz, conf=min(conf_sp, conf_cr), iou=0.5, retina_masks=True, verbose=False)[0]
        pr_by_c = {"solar_panel": [], "crack": []}
        if res.masks is not None and res.boxes is not None:
            for xy, cls_id, cf in zip(res.masks.xy, res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                if len(xy) < 3:
                    continue
                cname = "solar_panel" if int(cls_id) == 0 else "crack"
                if (cname == "solar_panel" and cf < conf_sp) or (cname == "crack" and cf < conf_cr):
                    continue
                pr_by_c[cname].append(simplify_poly(xy, 0.012))
        for c in ("solar_panel", "crack"):
            pr, gt = pr_by_c[c], gt_by_c[c]
            stats[c]["P"] += len(pr)
            stats[c]["G"] += len(gt)
            if pr and gt:
                mat = poly_iou_matrix(pr, gt, H, W)
                ri, ci = linear_sum_assignment(-mat)
                for r_i, c_i in zip(ri, ci):
                    if mat[r_i, c_i] >= 0.5:
                        stats[c]["S"] += float(mat[r_i, c_i])
                        stats[c]["TP"] += 1
    out = {}
    for c, st in stats.items():
        tiou = 2.0 * st["S"] / max(st["P"] + st["G"], 1)
        prec = st["TP"] / max(st["P"], 1)
        rec = st["TP"] / max(st["G"], 1)
        miou = st["S"] / max(st["TP"], 1)
        out[c] = {"TIoU": round(tiou, 5), "P": st["P"], "G": st["G"], "TP": st["TP"], "Prec": round(prec, 4), "Rec": round(rec, 4), "mean_IoU": round(miou, 4)}
    return out


def eval_tiou_ir(model_path, imgsz=960, conf=0.25):
    model = YOLO(str(model_path))
    groups = load_groups()
    val_fids = sorted([fid for fid, g in groups.items() if g in FOLD0])
    S, P, G, TP = 0.0, 0, 0, 0
    for fid in val_fids:
        img_p = TRAIN_ROOT / "IR" / "image" / f"{fid}.jpg"
        lbl_p = TRAIN_ROOT / "IR" / "label" / f"{fid}.json"
        im = cv2.imread(str(img_p))
        H, W = im.shape[:2]
        gt = [pts for _, pts in parse_labelme_polys(lbl_p, {"solar_panel", "hotspot"})]
        res = model.predict(str(img_p), imgsz=imgsz, conf=conf, iou=0.5, retina_masks=True, verbose=False)[0]
        pr = []
        if res.masks is not None:
            for xy in res.masks.xy:
                if len(xy) >= 3:
                    pr.append(simplify_poly(xy, 0.02))
        P += len(pr); G += len(gt)
        if pr and gt:
            mat = poly_iou_matrix(pr, gt, H, W)
            ri, ci = linear_sum_assignment(-mat)
            for r_i, c_i in zip(ri, ci):
                if mat[r_i, c_i] >= 0.5:
                    S += float(mat[r_i, c_i]); TP += 1
    tiou = 2.0 * S / max(P + G, 1)
    return {"TIoU": round(tiou, 5), "P": P, "G": G, "TP": TP, "Prec": round(TP / max(P, 1), 4), "Rec": round(TP / max(G, 1), 4), "mean_IoU": round(S / max(TP, 1), 4)}


def compare_test_vs_gdl(eo_pt, ir_pt):
    """Compare our Track 2 EO & IR predictions on test set against gdl_del195.json (agreement / IoU / count)."""
    gdl = json.loads(GDL_DEL195.read_text(encoding="utf-8"))
    eo_m = YOLO(str(eo_pt))
    ir_m = YOLO(str(ir_pt))

    # Sample all 200 color IR + 100 EO images for fast exact comparison
    eo_keys = sorted([k for k in gdl.keys() if k.startswith("test/EO/")])
    ir_keys = sorted([k for k in gdl.keys() if k.startswith("test/IR/")])

    eo_sp_p, eo_sp_g, eo_sp_s = 0, 0, 0.0
    eo_cr_p, eo_cr_g, eo_cr_s = 0, 0, 0.0
    for k in eo_keys:
        img_p = TEST_ROOT.parent / k
        im = cv2.imread(str(img_p))
        H, W = im.shape[:2]
        g_sp = [np.asarray(o["points"], dtype=np.float32) for o in gdl[k] if o.get("label") == "solar_panel" and len(o.get("points", [])) >= 3]
        g_cr = [np.asarray(o["points"], dtype=np.float32) for o in gdl[k] if o.get("label") == "crack" and len(o.get("points", [])) >= 3]
        res = eo_m.predict(str(img_p), imgsz=1024, conf=0.25, iou=0.5, retina_masks=True, verbose=False)[0]
        p_sp, p_cr = [], []
        if res.masks is not None and res.boxes is not None:
            for xy, cid in zip(res.masks.xy, res.boxes.cls.cpu().numpy()):
                if len(xy) < 3: continue
                if int(cid) == 0: p_sp.append(simplify_poly(xy, 0.012))
                else: p_cr.append(simplify_poly(xy, 0.012))
        eo_sp_p += len(p_sp); eo_sp_g += len(g_sp)
        if p_sp and g_sp:
            m = poly_iou_matrix(p_sp, g_sp, H, W)
            ri, ci = linear_sum_assignment(-m)
            eo_sp_s += sum(float(m[r, c]) for r, c in zip(ri, ci) if m[r, c] >= 0.5)
        eo_cr_p += len(p_cr); eo_cr_g += len(g_cr)
        if p_cr and g_cr:
            m = poly_iou_matrix(p_cr, g_cr, H, W)
            ri, ci = linear_sum_assignment(-m)
            eo_cr_s += sum(float(m[r, c]) for r, c in zip(ri, ci) if m[r, c] >= 0.5)

    ir_col_p, ir_col_g, ir_col_s = 0, 0, 0.0
    ir_gry_p, ir_gry_g, ir_gry_s = 0, 0, 0.0
    for k in ir_keys:
        img_p = TEST_ROOT.parent / k
        im = cv2.imread(str(img_p))
        H, W = im.shape[:2]
        diff = int(np.abs(im[:, :, 0].astype(int) - im[:, :, 1].astype(int)).max() + np.abs(im[:, :, 1].astype(int) - im[:, :, 2].astype(int)).max())
        is_pal = diff > 3
        g_all = [np.asarray(o["points"], dtype=np.float32) for o in gdl[k] if o.get("label") in ("solar_panel", "hotspot") and len(o.get("points", [])) >= 3]
        res = ir_m.predict(str(img_p), imgsz=800, conf=0.25, iou=0.5, retina_masks=True, verbose=False)[0]
        p_all = [simplify_poly(xy, 0.02) for xy in (res.masks.xy if res.masks is not None else []) if len(xy) >= 3]
        s_val = 0.0
        if p_all and g_all:
            m = poly_iou_matrix(p_all, g_all, H, W)
            ri, ci = linear_sum_assignment(-m)
            s_val = sum(float(m[r, c]) for r, c in zip(ri, ci) if m[r, c] >= 0.5)
        if is_pal:
            ir_col_p += len(p_all); ir_col_g += len(g_all); ir_col_s += s_val
        else:
            ir_gry_p += len(p_all); ir_gry_g += len(g_all); ir_gry_s += s_val

    return {
        "test_eo_vs_gdl_solar_panel": {"agree_TIoU": round(2 * eo_sp_s / max(eo_sp_p + eo_sp_g, 1), 5), "ours": eo_sp_p, "gdl": eo_sp_g},
        "test_eo_vs_gdl_crack": {"agree_TIoU": round(2 * eo_cr_s / max(eo_cr_p + eo_cr_g, 1), 5), "ours": eo_cr_p, "gdl": eo_cr_g},
        "test_ir_color_vs_gdl_panel": {"agree_TIoU": round(2 * ir_col_s / max(ir_col_p + ir_col_g, 1), 5), "ours": ir_col_p, "gdl": ir_col_g},
        "test_ir_gray_vs_gdl_panel": {"agree_TIoU": round(2 * ir_gry_s / max(ir_gry_p + ir_gry_g, 1), 5), "ours": ir_gry_p, "gdl": ir_gry_g},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["eo", "ir", "eval_all"], required=True)
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()

    eo_best = BEST_DIR / "track2_eo_y26l_1280.pt"
    ir_best = BEST_DIR / "track2_ir_y26l_960.pt"

    if args.task == "eo":
        yaml_p = prepare_eo_dataset()
        model = YOLO("yolo26m-seg.pt")
        model.train(
            data=str(yaml_p),
            epochs=args.epochs,
            imgsz=1024,
            batch=4,
            project=str(WORK_ROOT / "runs"),
            name="eo_y26m_1024",
            exist_ok=True,
            workers=0,
            seed=42,
            overlap_mask=True,
            mask_ratio=4,
            mosaic=0.3,
            close_mosaic=8,
            patience=15,
        )
        shutil.copy2(WORK_ROOT / "runs/eo_y26m_1024/weights/best.pt", eo_best)
        res = eval_tiou_eo(eo_best, imgsz=1024)
        print(f"[TRACK2 EO FOLD0 TIoU] {res}", flush=True)

    elif args.task == "ir":
        yaml_p = prepare_ir_dataset()
        model = YOLO("yolo26l-seg.pt")
        model.train(
            data=str(yaml_p),
            epochs=args.epochs,
            imgsz=800,
            batch=4,
            project=str(WORK_ROOT / "runs"),
            name="ir_y26l_800",
            exist_ok=True,
            workers=0,
            seed=42,
            overlap_mask=True,
            mask_ratio=4,
            mosaic=0.3,
            scale=0.6,
            close_mosaic=8,
            patience=15,
        )
        shutil.copy2(WORK_ROOT / "runs/ir_y26l_800/weights/best.pt", ir_best)
        res = eval_tiou_ir(ir_best, imgsz=800)
        print(f"[TRACK2 IR FOLD0 TIoU] {res}", flush=True)

    elif args.task == "eval_all":
        eo_val = eval_tiou_eo(eo_best, imgsz=1024)
        ir_val = eval_tiou_ir(ir_best, imgsz=800)
        cmp = compare_test_vs_gdl(eo_best, ir_best)
        rep = {"fold0_eo": eo_val, "fold0_ir": ir_val, "test_vs_gdl_del195": cmp}
        OUT_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
