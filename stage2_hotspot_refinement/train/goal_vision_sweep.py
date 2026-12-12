import csv
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/goal_work/hf_cache")
os.environ.setdefault("TORCH_HOME", "/tmp/goal_work/torch_cache")

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DATA_ROOT = Path("/mnt/data/資料集")
TRAIN_IR = DATA_ROOT / "9_16_train_set/train/IR"
GROUPS_CSV = DATA_ROOT / "SolarDefectDataset_supplement/train_groups.csv"
BEST_DIR = Path("/mnt/data/gemma4-hotspot/goal_best")
LB_PATH = Path("/mnt/data/gemma4-hotspot/goal_leaderboard.json")
TMP_DIR = Path("/tmp/goal_work")

FOLD0_GROUPS = {"G04", "G05", "G06", "G08", "G09"}
EVAL_COLORMAPS = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_MAGMA, cv2.COLORMAP_HOT]
TRAIN_COLORMAPS = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_MAGMA, cv2.COLORMAP_HOT, cv2.COLORMAP_PLASMA, cv2.COLORMAP_TURBO]


def average_precision(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = int(y_sorted.sum())
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float((prec * y_sorted).sum() / n_pos)


def best_f1(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = int(y_sorted.sum())
    if n_pos == 0:
        return 0.0, 0.0, 0.0, 0.0
    tp = np.cumsum(y_sorted)
    f1s = 2 * tp / np.maximum(1, np.arange(1, len(y_sorted) + 1) + n_pos)
    idx = int(np.argmax(f1s))
    return float(f1s[idx]), float(tp[idx] / (idx + 1)), float(tp[idx] / n_pos), float(y_score[order[idx]])


def load_all_data():
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(GROUPS_CSV.open(encoding="utf-8"))}
    images_gray = {}
    train_items, val_items = [], []
    lbl_dir = TRAIN_IR / "label"
    img_dir = TRAIN_IR / "image"
    for lbl_path in sorted(lbl_dir.glob("*.json")):
        fid = lbl_path.stem
        g = groups[fid]
        bgr = cv2.imread(str(img_dir / f"{fid}.jpg"), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        images_gray[fid] = gray
        meta = json.loads(lbl_path.read_text(encoding="utf-8"))
        target = val_items if g in FOLD0_GROUPS else train_items
        for idx, s in enumerate(meta.get("shapes", [])):
            lbl = s.get("label")
            if lbl not in ("hotspot", "solar_panel"):
                continue
            pts = np.asarray(s["points"], dtype=np.float32)
            target.append({
                "id": f"{fid}_{idx:03d}",
                "frame_id": fid,
                "group": g,
                "pts": pts,
                "y": 1 if lbl == "hotspot" else 0,
            })
    return images_gray, train_items, val_items


def extract_4ch_crop(gray, pts, img_size=224, context_scale=1.8, cmap=None, augment=False, rng=None):
    h, w = gray.shape[:2]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if augment and rng is not None:
        context_scale = context_scale * rng.uniform(0.9, 1.15)
    half = max(112.0, context_scale * max(bw, bh))
    cx1 = max(0, int(round(cx - half)))
    cy1 = max(0, int(round(cy - half)))
    cx2 = min(w, int(round(cx + half)))
    cy2 = min(h, int(round(cy + half)))

    sub_gray = gray[cy1:cy2, cx1:cx2]
    if augment and rng is not None and rng.random() < 0.5:
        alpha = rng.uniform(0.85, 1.15)
        beta = rng.uniform(-12, 12)
        sub_gray = np.clip(sub_gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if cmap is None:
        rgb = np.stack([sub_gray, sub_gray, sub_gray], axis=-1)
    else:
        bgr = cv2.applyColorMap(sub_gray, cmap)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    mask = np.zeros(sub_gray.shape[:2], dtype=np.uint8)
    shifted = np.round(pts - np.array([[cx1, cy1]], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask, [shifted], 255)

    rgb_res = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    mask_res = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

    if augment and rng is not None:
        if rng.random() < 0.5:
            rgb_res = np.ascontiguousarray(rgb_res[:, ::-1])
            mask_res = np.ascontiguousarray(mask_res[:, ::-1])
        if rng.random() < 0.5:
            rgb_res = np.ascontiguousarray(rgb_res[::-1, :])
            mask_res = np.ascontiguousarray(mask_res[::-1, :])
        k = rng.randint(0, 3)
        if k:
            rgb_res = np.ascontiguousarray(np.rot90(rgb_res, k))
            mask_res = np.ascontiguousarray(np.rot90(mask_res, k))

    x = np.empty((4, img_size, img_size), dtype=np.float32)
    x[:3] = rgb_res.transpose(2, 0, 1).astype(np.float32) / 255.0
    x[:3] = (x[:3] - 0.5) / 0.5
    x[3] = mask_res.astype(np.float32) / 255.0
    return torch.from_numpy(x)


class VisionTrainDS(Dataset):
    def __init__(self, images_gray, items, img_size=224, context_scale=1.8, palette_prob=0.5, neg_per_epoch=4000, seed=42):
        self.images_gray = images_gray
        self.pos = [it for it in items if it["y"] == 1]
        self.neg = [it for it in items if it["y"] == 0]
        self.img_size = img_size
        self.context_scale = context_scale
        self.palette_prob = palette_prob
        self.neg_per_epoch = neg_per_epoch
        self.rng = random.Random(seed)
        self.epoch_items = []
        self.resample()

    def resample(self):
        negs = self.rng.sample(self.neg, min(self.neg_per_epoch, len(self.neg)))
        # repeat positives 4x per epoch for balanced gradients
        self.epoch_items = self.pos * 4 + negs
        self.rng.shuffle(self.epoch_items)

    def __len__(self):
        return len(self.epoch_items)

    def __getitem__(self, idx):
        it = self.epoch_items[idx]
        gray = self.images_gray[it["frame_id"]]
        cmap = self.rng.choice(TRAIN_COLORMAPS) if self.rng.random() < self.palette_prob else None
        x = extract_4ch_crop(gray, it["pts"], self.img_size, self.context_scale, cmap=cmap, augment=True, rng=self.rng)
        return x, torch.tensor(it["y"], dtype=torch.float32)


class VisionEvalDS(Dataset):
    def __init__(self, images_gray, items, img_size=224, context_scale=1.8, palette=False):
        self.images_gray = images_gray
        self.items = items
        self.img_size = img_size
        self.context_scale = context_scale
        self.palette = palette

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        gray = self.images_gray[it["frame_id"]]
        cmap = None
        if self.palette:
            c_idx = int(hashlib.sha256(it["frame_id"].encode()).hexdigest()[:8], 16) % len(EVAL_COLORMAPS)
            cmap = EVAL_COLORMAPS[c_idx]
        x = extract_4ch_crop(gray, it["pts"], self.img_size, self.context_scale, cmap=cmap, augment=False)
        return x, it["y"], it["id"]


def build_model(arch: str, in_chans: int = 4):
    model = timm.create_model(arch, pretrained=True, in_chans=in_chans, num_classes=1)
    return model.cuda()


def focal_bce_loss(logits, targets, pos_weight=2.0, gamma=1.5):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    w = torch.where(targets > 0.5, pos_weight, 1.0)
    return (w * ((1 - pt) ** gamma) * bce).mean()


@torch.no_grad()
def eval_model(model, loader):
    model.eval()
    ys, scores, ids = [], [], []
    for x, y, item_ids in loader:
        x = x.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).squeeze(-1)
        ys.extend(y.tolist())
        scores.extend(logits.float().cpu().tolist())
        ids.extend(item_ids)
    ap = average_precision(ys, scores)
    f1, p, r, thr = best_f1(ys, scores)
    return {"ap": round(ap, 4), "f1": round(f1, 4), "p": round(p, 4), "r": round(r, 4), "thr": round(thr, 3)}, dict(zip(ids, scores))


def load_leaderboard():
    if LB_PATH.exists():
        return json.loads(LB_PATH.read_text(encoding="utf-8"))
    return {
        "best_mean_ap": 0.74455,
        "best_name": "gemma4_v2_baseline",
        "runs": [
            {"name": "gemma4_v2_baseline", "orig_ap": 0.7668, "palette_ap": 0.7223, "mean_ap": 0.74455, "orig_f1": 0.6583, "palette_f1": 0.6214}
        ],
    }


def save_leaderboard(lb):
    LB_PATH.write_text(json.dumps(lb, indent=2), encoding="utf-8")


def run_experiment(cfg, images_gray, train_items, val_items):
    name = cfg["name"]
    arch = cfg["arch"]
    img_size = cfg["img_size"]
    ctx = cfg["context_scale"]
    epochs = cfg["epochs"]
    lr = cfg["lr"]
    neg_k = cfg["neg_per_epoch"]
    pos_w = cfg["pos_weight"]
    pal_p = cfg["palette_prob"]

    print(f"\n=== Running {name} ({arch}, size={img_size}, ctx={ctx}, lr={lr}, neg={neg_k}, pw={pos_w}) ===", flush=True)
    torch.manual_seed(42)

    train_ds = VisionTrainDS(images_gray, train_items, img_size=img_size, context_scale=ctx, palette_prob=pal_p, neg_per_epoch=neg_k)
    val_orig_ds = VisionEvalDS(images_gray, val_items, img_size=img_size, context_scale=ctx, palette=False)
    val_pal_ds = VisionEvalDS(images_gray, val_items, img_size=img_size, context_scale=ctx, palette=True)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    val_orig_loader = DataLoader(val_orig_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    val_pal_loader = DataLoader(val_pal_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    model = build_model(arch, in_chans=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_loader))

    tmp_ckpt = TMP_DIR / f"{name}_best.pt"
    best_mean = -1.0
    best_res = None
    best_scores = None

    t0 = time.time()
    for ep in range(1, epochs + 1):
        train_ds.resample()
        model.train()
        tot_loss = 0.0
        for x, y in train_loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).squeeze(-1)
                loss = focal_bce_loss(logits.float(), y, pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())

        r_orig, s_orig = eval_model(model, val_orig_loader)
        r_pal, s_pal = eval_model(model, val_pal_loader)
        mean_ap = 0.5 * (r_orig["ap"] + r_pal["ap"])
        print(f"  Ep {ep:2d}/{epochs} ({time.time()-t0:.1f}s) loss={tot_loss/len(train_loader):.4f} | orig={r_orig['ap']} (f1={r_orig['f1']}) | pal={r_pal['ap']} (f1={r_pal['f1']}) | mean={mean_ap:.4f}", flush=True)
        if mean_ap > best_mean:
            best_mean = mean_ap
            best_res = {"orig": r_orig, "palette": r_pal, "mean_ap": round(mean_ap, 5)}
            best_scores = {"orig": s_orig, "palette": s_pal}
            torch.save({"model": model.state_dict(), "cfg": cfg, "res": best_res}, tmp_ckpt)

    lb = load_leaderboard()
    rec = {
        "name": name,
        "arch": arch,
        "img_size": img_size,
        "context_scale": ctx,
        "orig_ap": best_res["orig"]["ap"],
        "palette_ap": best_res["palette"]["ap"],
        "mean_ap": best_res["mean_ap"],
        "orig_f1": best_res["orig"]["f1"],
        "palette_f1": best_res["palette"]["f1"],
    }
    lb["runs"].append(rec)
    if best_res["mean_ap"] > lb["best_mean_ap"]:
        lb["best_mean_ap"] = best_res["mean_ap"]
        lb["best_name"] = name
        BEST_DIR.mkdir(parents=True, exist_ok=True)
        for old in BEST_DIR.glob("*"):
            old.unlink()
        shutil.copy2(tmp_ckpt, BEST_DIR / f"{name}_best.pt")
        (BEST_DIR / "best_scores_fold0.json").write_text(json.dumps(best_scores), encoding="utf-8")
        print(f"  >>> NEW RECORD! {name} mean_ap={best_res['mean_ap']:.5f} saved to {BEST_DIR}", flush=True)
    else:
        print(f"  --- Did not beat {lb['best_mean_ap']:.5f}; pruning {tmp_ckpt}", flush=True)
    if tmp_ckpt.exists():
        tmp_ckpt.unlink()
    save_leaderboard(lb)
    del model, opt, sched
    torch.cuda.empty_cache()
    return rec


def main():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    images_gray, train_items, val_items = load_all_data()
    print(f"Loaded train={len(train_items)} (pos={sum(x['y'] for x in train_items)}), val={len(val_items)} (pos={sum(x['y'] for x in val_items)})", flush=True)

    configs = [
        {"name": "convnext_small_224_ctx18", "arch": "convnext_small.fb_in22k_ft_in1k_384", "img_size": 224, "context_scale": 1.8, "epochs": 12, "lr": 1e-4, "neg_per_epoch": 4000, "pos_weight": 2.0, "palette_prob": 0.5},
        {"name": "convnext_base_256_ctx20", "arch": "convnext_base.fb_in22k_ft_in1k_384", "img_size": 256, "context_scale": 2.0, "epochs": 12, "lr": 8e-5, "neg_per_epoch": 5000, "pos_weight": 2.0, "palette_prob": 0.5},
        {"name": "convnext_small_224_ctx14", "arch": "convnext_small.fb_in22k_ft_in1k_384", "img_size": 224, "context_scale": 1.4, "epochs": 12, "lr": 1e-4, "neg_per_epoch": 4000, "pos_weight": 1.5, "palette_prob": 0.5},
        {"name": "dinov2_vitb14_224_ctx18", "arch": "vit_base_patch14_dinov2.lvd142m", "img_size": 518 if False else 224, "context_scale": 1.8, "epochs": 12, "lr": 3e-5, "neg_per_epoch": 4000, "pos_weight": 2.0, "palette_prob": 0.5},
    ]
    for cfg in configs:
        try:
            run_experiment(cfg, images_gray, train_items, val_items)
        except Exception as e:
            print(f"ERROR in {cfg['name']}: {e}", flush=True)


if __name__ == "__main__":
    main()