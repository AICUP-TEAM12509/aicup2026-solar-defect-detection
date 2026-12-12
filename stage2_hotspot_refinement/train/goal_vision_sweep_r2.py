import copy
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/goal_work/hf_cache")
os.environ.setdefault("TORCH_HOME", "/tmp/goal_work/torch_cache")

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, "/mnt/data/gemma4-hotspot")
from goal_vision_sweep import (
    BEST_DIR,
    EVAL_COLORMAPS,
    TMP_DIR,
    TRAIN_COLORMAPS,
    average_precision,
    best_f1,
    load_all_data,
    load_leaderboard,
    save_leaderboard,
)
import hashlib
import random


def extract_crop_tensor(gray, pts, img_size=256, context_scale=2.0, cmap=None, augment=False, rng=None, add_rel_ch=False):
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

    n_ch = 5 if add_rel_ch else 4
    x = np.empty((n_ch, img_size, img_size), dtype=np.float32)
    x[:3] = rgb_res.transpose(2, 0, 1).astype(np.float32) / 255.0
    x[:3] = (x[:3] - 0.5) / 0.5
    x[3] = mask_res.astype(np.float32) / 255.0
    if add_rel_ch:
        lum = cv2.cvtColor(rgb_res, cv2.COLOR_RGB2GRAY).astype(np.float32)
        non_bg = lum[lum > 10]
        med = float(np.median(non_bg)) if len(non_bg) > 10 else 0.0
        mad = float(np.median(np.abs(non_bg - med))) if len(non_bg) > 10 else 1.0
        x[4] = np.clip((lum - med) / max(10.0, 1.4826 * mad), -3.0, 3.0) / 3.0
    return torch.from_numpy(x)


class TrainDS(Dataset):
    def __init__(self, images_gray, items, img_size, context_scale, palette_prob, neg_per_epoch, add_rel_ch=False, seed=42):
        self.images_gray = images_gray
        self.pos = [it for it in items if it["y"] == 1]
        self.neg = [it for it in items if it["y"] == 0]
        self.img_size = img_size
        self.context_scale = context_scale
        self.palette_prob = palette_prob
        self.neg_per_epoch = neg_per_epoch
        self.add_rel_ch = add_rel_ch
        self.rng = random.Random(seed)
        self.epoch_items = []
        self.resample()

    def resample(self):
        negs = self.rng.sample(self.neg, min(self.neg_per_epoch, len(self.neg)))
        self.epoch_items = self.pos * 4 + negs
        self.rng.shuffle(self.epoch_items)

    def __len__(self):
        return len(self.epoch_items)

    def __getitem__(self, idx):
        it = self.epoch_items[idx]
        gray = self.images_gray[it["frame_id"]]
        cmap = self.rng.choice(TRAIN_COLORMAPS) if self.rng.random() < self.palette_prob else None
        x = extract_crop_tensor(gray, it["pts"], self.img_size, self.context_scale, cmap=cmap, augment=True, rng=self.rng, add_rel_ch=self.add_rel_ch)
        return x, torch.tensor(it["y"], dtype=torch.float32)


class EvalDS(Dataset):
    def __init__(self, images_gray, items, img_size, context_scale, palette=False, add_rel_ch=False):
        self.images_gray = images_gray
        self.items = items
        self.img_size = img_size
        self.context_scale = context_scale
        self.palette = palette
        self.add_rel_ch = add_rel_ch

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        gray = self.images_gray[it["frame_id"]]
        cmap = None
        if self.palette:
            c_idx = int(hashlib.sha256(it["frame_id"].encode()).hexdigest()[:8], 16) % len(EVAL_COLORMAPS)
            cmap = EVAL_COLORMAPS[c_idx]
        x = extract_crop_tensor(gray, it["pts"], self.img_size, self.context_scale, cmap=cmap, augment=False, add_rel_ch=self.add_rel_ch)
        return x, it["y"], it["id"]


def build_model(arch, in_chans, dynamic_img=False):
    kw = dict(pretrained=True, in_chans=in_chans, num_classes=1)
    if dynamic_img:
        kw["dynamic_img_size"] = True
    return timm.create_model(arch, **kw).cuda()


def update_ema(ema_model, model, decay=0.985):
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.data.copy_(b.data)


def smooth_focal_bce(logits, targets, pos_weight=1.5, gamma=1.5, smooth=0.04):
    t_smooth = targets * (1.0 - smooth) + 0.5 * smooth
    bce = F.binary_cross_entropy_with_logits(logits, t_smooth, reduction="none")
    bce_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce_raw)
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


def run_exp(cfg, images_gray, train_items, val_items):
    name = cfg["name"]
    arch = cfg["arch"]
    img_size = cfg["img_size"]
    ctx = cfg["context_scale"]
    epochs = cfg["epochs"]
    lr = cfg["lr"]
    neg_k = cfg["neg_per_epoch"]
    pos_w = cfg["pos_weight"]
    add_rel = cfg.get("add_rel_ch", False)
    in_ch = 5 if add_rel else 4
    bs = cfg.get("batch_size", 64)

    print(f"\n=== Running {name} ({arch}, size={img_size}, ctx={ctx}, ch={in_ch}, lr={lr}) ===", flush=True)
    torch.manual_seed(42)

    train_ds = TrainDS(images_gray, train_items, img_size, ctx, 0.5, neg_k, add_rel_ch=add_rel)
    val_orig_ds = EvalDS(images_gray, val_items, img_size, ctx, palette=False, add_rel_ch=add_rel)
    val_pal_ds = EvalDS(images_gray, val_items, img_size, ctx, palette=True, add_rel_ch=add_rel)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True)
    val_orig_loader = DataLoader(val_orig_ds, batch_size=bs * 2, shuffle=False, num_workers=4, pin_memory=True)
    val_pal_loader = DataLoader(val_pal_ds, batch_size=bs * 2, shuffle=False, num_workers=4, pin_memory=True)

    model = build_model(arch, in_chans=in_ch, dynamic_img=cfg.get("dynamic_img", False))
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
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
                loss = smooth_focal_bce(logits.float(), y, pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_model, model, decay=0.985)
            tot_loss += float(loss.item())

        r_orig, s_orig = eval_model(ema_model, val_orig_loader)
        r_pal, s_pal = eval_model(ema_model, val_pal_loader)
        mean_ap = 0.5 * (r_orig["ap"] + r_pal["ap"])
        print(f"  Ep {ep:2d}/{epochs} ({time.time()-t0:.1f}s) loss={tot_loss/len(train_loader):.4f} | orig={r_orig['ap']} (f1={r_orig['f1']}) | pal={r_pal['ap']} (f1={r_pal['f1']}) | mean={mean_ap:.4f}", flush=True)
        if mean_ap > best_mean:
            best_mean = mean_ap
            best_res = {"orig": r_orig, "palette": r_pal, "mean_ap": round(mean_ap, 5)}
            best_scores = {"orig": s_orig, "palette": s_pal}
            torch.save({"model": ema_model.state_dict(), "cfg": cfg, "res": best_res}, tmp_ckpt)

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
    del model, ema_model, opt, sched
    torch.cuda.empty_cache()


def main():
    images_gray, train_items, val_items = load_all_data()
    configs = [
        {"name": "convnext_base_320_ctx20_ema", "arch": "convnext_base.fb_in22k_ft_in1k_384", "img_size": 320, "context_scale": 2.0, "epochs": 14, "lr": 4e-5, "neg_per_epoch": 5000, "pos_weight": 1.5, "batch_size": 48},
        {"name": "convnext_small_320_ctx18_ema", "arch": "convnext_small.fb_in22k_ft_in1k_384", "img_size": 320, "context_scale": 1.8, "epochs": 14, "lr": 5e-5, "neg_per_epoch": 5000, "pos_weight": 1.5, "batch_size": 64},
        {"name": "dinov2_vitb14_336_ctx18_ema", "arch": "vit_base_patch14_dinov2.lvd142m", "img_size": 336, "context_scale": 1.8, "epochs": 12, "lr": 2e-5, "neg_per_epoch": 4500, "pos_weight": 1.5, "batch_size": 32, "dynamic_img": True},
        {"name": "convnext_base_256_ctx20_5ch_ema", "arch": "convnext_base.fb_in22k_ft_in1k_384", "img_size": 256, "context_scale": 2.0, "epochs": 14, "lr": 4e-5, "neg_per_epoch": 5000, "pos_weight": 1.5, "batch_size": 64, "add_rel_ch": True},
    ]
    for cfg in configs:
        try:
            run_exp(cfg, images_gray, train_items, val_items)
        except Exception as e:
            print(f"ERROR in {cfg['name']}: {e}", flush=True)


if __name__ == "__main__":
    main()