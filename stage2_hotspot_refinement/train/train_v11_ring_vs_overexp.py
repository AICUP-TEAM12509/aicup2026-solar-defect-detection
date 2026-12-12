import copy
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_HOME", "/tmp/goal_work/torch_cache")
os.environ.setdefault("HF_HOME", "/tmp/goal_work/hf_cache")

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/mnt/data/gemma4-hotspot")
from goal_vision_sweep import BEST_DIR, DATA_ROOT, average_precision, best_f1
from goal_vision_sweep_r2 import update_ema
from train_v6_physics_compliant import invert_inferno_bgr_gpu, make_physics_3ch

PVHSD_MASKED = Path("/tmp/pvhsd2025_masked")
TEST_ROOT = DATA_ROOT / "9_30_test_set"
GDL_BASE = Path("/tmp/goal_work/gdl_del195.json")
OUT_SCORES = Path("/mnt/data/gemma4-hotspot/test_ir_v11_ring_scores.json")
OUT_REPORT = Path("/mnt/data/gemma4-hotspot/v11_val_report.json")
IMG_SZ = 224


def crop_panel_with_ctx(bgr, gray, pts, pad_ratio=0.28):
    H, W = bgr.shape[:2]
    arr = np.asarray(pts, dtype=np.float32)
    x1, y1 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x2, y2 = float(arr[:, 0].max()), float(arr[:, 1].max())
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(bw, bh) * (1.0 + 2.0 * pad_ratio)
    ix1 = int(round(cx - side * 0.5)); iy1 = int(round(cy - side * 0.5))
    ix2 = int(round(cx + side * 0.5)); iy2 = int(round(cy + side * 0.5))
    # Pad safely if outside frame
    pl = max(0, -ix1); pt = max(0, -iy1)
    pr = max(0, ix2 - W); pb = max(0, iy2 - H)
    cx1 = max(0, ix1); cy1 = max(0, iy1); cx2 = min(W, ix2); cy2 = min(H, iy2)
    cb = bgr[cy1:cy2, cx1:cx2]
    cg = gray[cy1:cy2, cx1:cx2]
    if pl or pt or pr or pb:
        cb = cv2.copyMakeBorder(cb, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cg = cv2.copyMakeBorder(cg, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
    # Local panel polygon in crop coordinates
    lpts = arr - np.array([[ix1, iy1]], dtype=np.float32)
    return cb, cg, lpts


def synth_uniform_overexposure(bgr, gray, rng):
    """Hard Negative: simulate uniform bright/overexposed normal panel + neighbors (no localized hotspot)."""
    g = gray.astype(np.float32)
    # Smooth low-frequency illumination ramp + global high exposure shift
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = rng.uniform(-12.0, 12.0) * (xx / max(w, 1) - 0.5)
    gy = rng.uniform(-12.0, 12.0) * (yy / max(h, 1) - 0.5)
    gain = rng.uniform(1.12, 1.40)
    bias = rng.uniform(35.0, 88.0)
    g_ov = np.clip(g * gain + bias + gx + gy, 0, 255).astype(np.uint8)
    # Preserve black background pixels
    bg = gray < 8
    g_ov[bg] = 0
    b_ov = cv2.applyColorMap(g_ov, cv2.COLORMAP_INFERNO)
    b_ov[bg] = 0
    # Slight blend toward bright white-yellow saturation like real DJI INFERNO overexposure
    sat_mask = g_ov > 235
    if sat_mask.any():
        b_ov[sat_mask] = np.clip(b_ov[sat_mask].astype(np.float32) * 0.5 + 127.5, 0, 255).astype(np.uint8)
    return b_ov, g_ov


def synth_white_ring_hotspot(bgr, gray, lpts, rng):
    """Hard Positive: inject a large elongated / white-ring saturated hotspot inside the panel polygon."""
    # Often occurs on already-warm/bright panels (so also optionally warm up the panel slightly!)
    if rng.random() < 0.65:
        bgr, gray = synth_uniform_overexposure(bgr, gray, rng)
    h, w = gray.shape
    pm = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(pm, [np.round(lpts).astype(np.int32)], 1)
    ys, xs = np.where(pm > 0)
    if len(ys) < 16:
        return bgr, gray

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bw, bh = max(6, x2 - x1), max(6, y2 - y1)

    # Choose elongated lobe / oval / rectangle inside panel (edge or interior)
    cx = int(rng.uniform(x1 + 0.15 * bw, x2 - 0.15 * bw))
    cy = int(rng.uniform(y1 + 0.15 * bh, y2 - 0.15 * bh))
    ax = max(2, int(rng.uniform(0.14, 0.32) * bw))
    ay = max(3, int(rng.uniform(0.18, 0.42) * bh))
    angle = rng.choice([0, 0, 0, 90, rng.uniform(-15, 15)])

    g_out = gray.astype(np.float32).copy()
    blob = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(blob, (cx, cy), (ax, ay), angle, 0, 360, 1.0, -1)
    blob = cv2.GaussianBlur(blob, (0, 0), sigmaX=max(0.8, 0.25 * min(ax, ay)))
    blob = blob * (pm > 0).astype(np.float32)

    # Push lobe to saturated white plateau
    g_out = np.maximum(g_out, 255.0 * blob + g_out * (1.0 - blob))

    # 70% chance: add thermal saturation inversion ring (bright white rim around grayish-white core!)
    if rng.random() < 0.70 and ax >= 3 and ay >= 4:
        core = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(core, (cx, cy), (max(1, int(ax * 0.58)), max(1, int(ay * 0.58))), angle, 0, 360, 1.0, -1)
        core = cv2.GaussianBlur(core, (0, 0), sigmaX=0.7) * (pm > 0).astype(np.float32)
        core_drop = rng.uniform(18.0, 42.0)
        g_out = np.clip(g_out - core * core_drop, 0, 255)

    g_u8 = np.clip(g_out, 0, 255).astype(np.uint8)
    b_out = cv2.applyColorMap(g_u8, cv2.COLORMAP_INFERNO)
    b_out[gray < 8] = 0
    # Render bright white rim + slightly gray core in BGR too (matching DJI thermal saturation ring!)
    ring_pix = (blob > 0.45) & (g_u8 > 238)
    b_out[ring_pix] = np.clip(b_out[ring_pix].astype(np.float32) * 0.35 + 165.0, 0, 255).astype(np.uint8)
    return b_out, g_u8


def build_crop_6ch(bgr, gray):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    phys = make_physics_3ch(gray)
    x = np.concatenate([rgb, phys], axis=-1)
    x = cv2.resize(x, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR)
    return x


def load_pvhsd_panels():
    meta = json.loads((PVHSD_MASKED / "panels_meta.json").read_text(encoding="utf-8"))
    tr_pos, tr_neg, val_all = [], [], []
    for stem, rec in sorted(meta.items()):
        img_p = str(PVHSD_MASKED / "images" / f"{stem}.jpg")
        gray_p = str(PVHSD_MASKED / "gray_lut" / f"{stem}.png")
        for p in rec["panels"]:
            item = {"img_p": img_p, "gray_p": gray_p, "pts": p["pts"], "y": int(p["y"])}
            if rec["split"] == "val":
                val_all.append(item)
            else:
                if item["y"] == 1:
                    tr_pos.append(item)
                else:
                    tr_neg.append(item)
    print(f"Loaded PV-HSD panels: tr_pos={len(tr_pos)}, tr_neg={len(tr_neg)}, val={len(val_all)}", flush=True)
    return tr_pos, tr_neg, val_all


class RingContrastiveTrainDS(Dataset):
    def __init__(self, tr_pos, tr_neg, n_neg_per_ep=24000, n_syn_pos=6000, seed=42):
        self.tr_pos = tr_pos
        self.tr_neg = tr_neg
        self.n_neg_per_ep = n_neg_per_ep
        self.n_syn_pos = n_syn_pos
        self.rng = random.Random(seed)
        self.epoch_items = []
        self.resample_epoch(0)

    def resample_epoch(self, ep):
        r = random.Random(42 + ep * 131)
        items = [(it, "real_pos") for it in self.tr_pos]
        syn_pos_srcs = r.sample(self.tr_neg, min(self.n_syn_pos, len(self.tr_neg)))
        items += [(it, "syn_ring_pos") for it in syn_pos_srcs]
        neg_srcs = r.sample(self.tr_neg, min(self.n_neg_per_ep, len(self.tr_neg)))
        for idx, it in enumerate(neg_srcs):
            kind = "syn_overexp_neg" if (idx % 10) < 4 else "real_neg"
            items.append((it, kind))
        r.shuffle(items)
        self.epoch_items = items

    def __len__(self):
        return len(self.epoch_items)

    def __getitem__(self, idx):
        it, kind = self.epoch_items[idx]
        bgr = cv2.imread(it["img_p"])
        g = cv2.imread(it["gray_p"], cv2.IMREAD_GRAYSCALE)
        cb, cg, lpts = crop_panel_with_ctx(bgr, g, it["pts"], pad_ratio=0.28)
        y = 1.0 if kind in ("real_pos", "syn_ring_pos") else 0.0
        if kind == "syn_ring_pos":
            cb, cg = synth_white_ring_hotspot(cb, cg, lpts, self.rng)
        elif kind == "syn_overexp_neg":
            cb, cg = synth_uniform_overexposure(cb, cg, self.rng)

        # Simulate test high-alt scale + JPEG blur
        if self.rng.random() < 0.60:
            sc = self.rng.uniform(0.65, 0.85)
            h, w = cb.shape[:2]
            nh, nw = max(16, int(h * sc)), max(16, int(w * sc))
            cb = cv2.resize(cb, (nw, nh), interpolation=cv2.INTER_AREA)
            cg = cv2.resize(cg, (nw, nh), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", cb, [int(cv2.IMWRITE_JPEG_QUALITY), self.rng.randint(62, 88)])
            if ok:
                cb = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        x = build_crop_6ch(cb, cg)
        if self.rng.random() < 0.5:
            x = x[:, ::-1].copy()
        if self.rng.random() < 0.5:
            x = x[::-1, :].copy()
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.tensor(y, dtype=torch.float32)


class ValPanelDS(Dataset):
    def __init__(self, items, mode="real"):
        self.items = items
        self.mode = mode  # "real" or "hard_contrastive"

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        bgr = cv2.imread(it["img_p"])
        g = cv2.imread(it["gray_p"], cv2.IMREAD_GRAYSCALE)
        cb, cg, lpts = crop_panel_with_ctx(bgr, g, it["pts"], pad_ratio=0.28)
        y = it["y"]
        if self.mode == "hard_contrastive":
            rng = random.Random(10000 + idx)
            if idx % 2 == 0:
                cb, cg = synth_white_ring_hotspot(cb, cg, lpts, rng)
                y = 1
            else:
                cb, cg = synth_uniform_overexposure(cb, cg, rng)
                y = 0
        x = build_crop_6ch(cb, cg)
        return torch.from_numpy(x.transpose(2, 0, 1)), y


@torch.no_grad()
def eval_cls(model, loader):
    model.eval()
    ys, ss = [], []
    for bx, by in loader:
        bx = bx.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1 = model(bx).squeeze(-1).float()
            o2 = model(torch.flip(bx, dims=[3])).squeeze(-1).float()
            s = 0.5 * (o1 + o2)
        ss.extend(s.cpu().numpy().tolist())
        ys.extend(by.numpy().tolist())
    y = np.asarray(ys, dtype=np.int32)
    s = np.asarray(ss, dtype=np.float64)
    ap = average_precision(y, s)
    f1, p, r, thr = best_f1(y, s)
    return {"ap": round(float(ap), 4), "f1": round(float(f1), 4), "p": round(float(p), 4), "r": round(float(r), 4), "thr": round(float(thr), 3)}


@torch.no_grad()
def score_test_color_ir(model):
    t0 = time.time()
    model.eval()
    gdl = json.loads(GDL_BASE.read_text(encoding="utf-8"))
    out_map = {}
    n_imgs = 0
    BS = 64
    for fn, objs in sorted(gdl.items()):
        if not fn.startswith("test/IR/"):
            continue
        im = cv2.imread(str(TEST_ROOT / fn))
        if im is None:
            continue
        diff = int(np.abs(im[:, :, 0].astype(int) - im[:, :, 1].astype(int)).max() + np.abs(im[:, :, 1].astype(int) - im[:, :, 2].astype(int)).max())
        if diff <= 3:
            continue
        n_imgs += 1
        g = invert_inferno_bgr_gpu(im)
        crops, idxs = [], []
        for idx, o in enumerate(objs):
            if o.get("label") not in ("hotspot", "solar_panel"):
                continue
            pts = o.get("points", [])
            if len(pts) < 3:
                continue
            cb, cg, _ = crop_panel_with_ctx(im, g, pts, pad_ratio=0.28)
            crops.append(build_crop_6ch(cb, cg).transpose(2, 0, 1))
            idxs.append(idx)
        scores = []
        for i in range(0, len(crops), BS):
            chunk = crops[i : i + BS]
            n_real = len(chunk)
            if n_real < BS:
                chunk = chunk + [chunk[-1]] * (BS - n_real)
            bx = torch.from_numpy(np.stack(chunk, axis=0)).cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o1 = model(bx).squeeze(-1).float()
                o2 = model(torch.flip(bx, dims=[3])).squeeze(-1).float()
                s = (0.5 * (o1 + o2))[:n_real].cpu().numpy().tolist()
            scores.extend(s)
        out_map[fn] = [{"idx": i, "s11": round(float(sc), 4)} for i, sc in zip(idxs, scores)]
    OUT_SCORES.write_text(json.dumps(out_map), encoding="utf-8")
    print(f"Scored {n_imgs} color IR test images with v11 in {time.time()-t0:.1f}s -> {OUT_SCORES}", flush=True)


def main():
    t0 = time.time()
    tr_pos, tr_neg, val_all = load_pvhsd_panels()
    tr_ds = RingContrastiveTrainDS(tr_pos, tr_neg, n_neg_per_ep=24000, n_syn_pos=6000, seed=42)
    val_real_loader = DataLoader(ValPanelDS(val_all, mode="real"), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    # Hard contrastive val: 2,000 normal val panels -> 1,000 synthetic white-ring pos vs 1,000 synthetic uniform overexposed neg
    val_neg_sub = [x for x in val_all if x["y"] == 0][:2000]
    val_hard_loader = DataLoader(ValPanelDS(val_neg_sub, mode="hard_contrastive"), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    backbone = "caformer_b36.sail_in22k_ft_in1k_384"
    model = timm.create_model(backbone, pretrained=True, in_chans=6, num_classes=1).cuda()
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=2e-2)
    epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)
    loss_fn = nn.BCEWithLogitsLoss()

    best_comb = -1.0
    save_p = BEST_DIR / "v11_ring_vs_overexp_caformer.pt"
    for ep in range(1, epochs + 1):
        tr_ds.resample_epoch(ep)
        tr_loader = DataLoader(tr_ds, batch_size=48, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        model.train()
        loss_sum, nb = 0.0, 0
        for bx, by in tr_loader:
            bx = bx.cuda(non_blocking=True)
            by = by.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(bx).squeeze(-1)
            loss = loss_fn(logits.float(), by.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            update_ema(ema, model, 0.985)
            loss_sum += float(loss.item())
            nb += 1
        sched.step()
        r_real = eval_cls(ema, val_real_loader)
        r_hard = eval_cls(ema, val_hard_loader)
        comb = 0.5 * r_real["ap"] + 0.5 * r_hard["ap"]
        print(
            f"[v11_ring_caformer] ep={ep:02d}/{epochs} loss={loss_sum/nb:.4f} | "
            f"PV_val_real AP={r_real['ap']:.4f} F1={r_real['f1']:.4f} | "
            f"Hard_Ring_vs_Overexp AP={r_hard['ap']:.4f} F1={r_hard['f1']:.4f} | "
            f"comb={comb:.4f} ({time.time()-t0:.0f}s)",
            flush=True,
        )
        if comb > best_comb:
            best_comb = comb
            torch.save({"model": ema.state_dict(), "real": r_real, "hard": r_hard, "ep": ep}, save_p)

    ckpt = torch.load(save_p, map_location="cpu", weights_only=False)
    ema.load_state_dict(ckpt["model"])
    OUT_REPORT.write_text(json.dumps({"best_ep": ckpt["ep"], "real": ckpt["real"], "hard": ckpt["hard"]}, indent=2), encoding="utf-8")
    score_test_color_ir(ema)
    print(f"==> V11 COMPLETE! best_comb={best_comb:.4f} saved to {save_p}", flush=True)


if __name__ == "__main__":
    main()
