import copy
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_HOME", "/mnt/data/aicup-runtime/cache/torch")
os.environ.setdefault("HF_HOME", "/mnt/data/aicup-runtime/cache/huggingface")
os.environ["HF_HUB_DISABLE_XET"] = "1"

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/mnt/data/gemma4-hotspot")
from goal_vision_sweep import BEST_DIR, DATA_ROOT, average_precision, best_f1
from goal_vision_sweep_r2 import update_ema

PVHSD_MASKED = Path("/tmp/pvhsd2025_masked")
TEST_ROOT = DATA_ROOT / "9_30_test_set"
GDL_BASE = Path("/tmp/gdl_del195.json")
OUT_SCORES = Path("/mnt/data/gemma4-hotspot/test_ir_v12_gridres_scores.json")
OUT_REPORT = Path("/mnt/data/gemma4-hotspot/v12_val_report.json")
IMG_SZ = 224
WP, HP = 36, 54

# Instant 32x32x32 5-bit BGR->INFERNO 3D LUT
_lut_bgr = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.float32)
_grid = np.stack(np.meshgrid(np.arange(32) * 8 + 4, np.arange(32) * 8 + 4, np.arange(32) * 8 + 4, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float32)
LUT3D = ((_grid[:, None, :] - _lut_bgr[None, :, :]) ** 2).sum(axis=-1).argmin(axis=-1).astype(np.uint8).reshape(32, 32, 32)


def invert_inferno_fast(bgr):
    return LUT3D[bgr[:, :, 0] >> 3, bgr[:, :, 1] >> 3, bgr[:, :, 2] >> 3]


def extract_panel_patch(gray, bgr, pts):
    H, W = gray.shape
    arr = np.asarray(pts, dtype=np.float32)
    x1, y1 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x2, y2 = float(arr[:, 0].max()), float(arr[:, 1].max())
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    ix1 = max(0, int(round(x1 + 0.05 * bw))); ix2 = min(W, int(round(x2 - 0.05 * bw)))
    iy1 = max(0, int(round(y1 + 0.05 * bh))); iy2 = min(H, int(round(y2 - 0.05 * bh)))
    if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
        ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2) + 1), min(H, int(y2) + 1)
    gp = cv2.resize(gray[iy1:iy2, ix1:ix2], (WP, HP), interpolation=cv2.INTER_LINEAR)
    bp = cv2.resize(bgr[iy1:iy2, ix1:ix2], (WP, HP), interpolation=cv2.INTER_LINEAR)
    return gp, bp, (0.5 * (x1 + x2), 0.5 * (y1 + y2), bw, bh)


def build_gridres_6ch(tg_u8, tb_u8, ng_u8, nb_u8):
    """6-ch Method 2 Grid Neighbor-Aligned Residual tensor (224x224):
    ch0: target linear thermal gray [-1, 1]
    ch1: pixel-aligned thermal residual (T_g - N_g) / 40 [-1, 1]
    ch2: internal RGB Sobel gradient (white-ring boundary!) [-1, 1]
    ch3-5: pixel-aligned RGB residual (T_rgb - N_rgb) / 80 [-1, 1]
    """
    tg = tg_u8.astype(np.float32)
    ng = ng_u8.astype(np.float32)
    trgb = tb_u8[:, :, ::-1].astype(np.float32)
    nrgb = nb_u8[:, :, ::-1].astype(np.float32)

    ch0 = tg / 127.5 - 1.0
    ch1 = np.clip((tg - ng) / 40.0, -1.0, 1.0)
    gx = cv2.Sobel(trgb, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(trgb, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt((gx ** 2 + gy ** 2).sum(axis=-1))
    ch2 = np.clip(grad / 150.0, 0.0, 2.0) - 1.0
    ch345 = np.clip((trgb - nrgb) / 80.0, -1.0, 1.0)

    x = np.concatenate([ch0[:, :, None], ch1[:, :, None], ch2[:, :, None], ch345], axis=-1)
    x = cv2.resize(x, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR)
    return x


def load_all_pvhsd_in_ram():
    """Pre-extract all PV-HSD panel patches + grid-neighbor medians into RAM (~1.1 GB, ~15s load -> 25s/epoch!)."""
    t0 = time.time()
    meta = json.loads((PVHSD_MASKED / "panels_meta.json").read_text(encoding="utf-8"))
    tr_pos, tr_neg, val_all = [], [], []
    for stem, rec in sorted(meta.items()):
        im = cv2.imread(str(PVHSD_MASKED / "images" / f"{stem}.jpg"))
        if im is None:
            continue
        gray = invert_inferno_fast(im)
        panels = rec["panels"]
        if not panels:
            continue
        gps, bps, boxes = [], [], []
        for p in panels:
            gp, bp, bx = extract_panel_patch(gray, im, p["pts"])
            gps.append(gp); bps.append(bp); boxes.append(bx)

        is_val = (rec["split"] == "val")
        for i, p in enumerate(panels):
            cx, cy, bw, bh = boxes[i]
            nbrs = []
            for j, (nx, ny, _, _) in enumerate(boxes):
                if j == i:
                    continue
                dx, dy = abs(nx - cx), abs(ny - cy)
                if (dx < 1.8 * bw and dy < 0.45 * bh) or (dy < 1.6 * bh and dx < 0.45 * bw):
                    nbrs.append((dx + dy, j))
            nbrs.sort()
            nbr_idxs = [j for _, j in nbrs[:4]]
            if nbr_idxs:
                ng = np.median(np.stack([gps[j] for j in nbr_idxs], axis=0), axis=0).astype(np.uint8)
                nb = np.median(np.stack([bps[j] for j in nbr_idxs], axis=0), axis=0).astype(np.uint8)
            else:
                # Fallback to own blurred background if isolated
                ng = cv2.GaussianBlur(gps[i], (15, 15), 5.0)
                nb = cv2.GaussianBlur(bps[i], (15, 15), 5.0)
            item = (gps[i], bps[i], ng, nb, int(p["y"]))
            if is_val:
                val_all.append(item)
            else:
                if item[4] == 1:
                    tr_pos.append(item)
                else:
                    tr_neg.append(item)
    print(f"Loaded PV-HSD Grid-Residual in RAM in {time.time()-t0:.1f}s: tr_pos={len(tr_pos)}, tr_neg={len(tr_neg)}, val={len(val_all)}", flush=True)
    return tr_pos, tr_neg, val_all


class GridResTrainDS(Dataset):
    def __init__(self, tr_pos, tr_neg, n_neg_per_ep=28000, seed=42):
        self.tr_pos = tr_pos
        self.tr_neg = tr_neg
        self.n_neg_per_ep = n_neg_per_ep
        self.rng = random.Random(seed)
        self.items = []
        self.resample(0)

    def resample(self, ep):
        r = random.Random(101 + ep * 97)
        self.items = list(self.tr_pos) + r.sample(self.tr_neg, min(self.n_neg_per_ep, len(self.tr_neg)))
        r.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        tg, tb, ng, nb, y = self.items[idx]
        # Random uniform exposure shift applied IDENTICALLY to target & neighbors (teaches overexposure invariance!)
        if self.rng.random() < 0.50:
            gain = self.rng.uniform(0.88, 1.32)
            bias = self.rng.uniform(-15.0, 65.0)
            tg = np.clip(tg.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
            ng = np.clip(ng.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
            tb = cv2.applyColorMap(tg, cv2.COLORMAP_INFERNO)
            nb = cv2.applyColorMap(ng, cv2.COLORMAP_INFERNO)
        # Random high-alt blur
        if self.rng.random() < 0.45:
            sig = self.rng.uniform(0.3, 0.9)
            tg = cv2.GaussianBlur(tg, (0, 0), sigmaX=sig)
            tb = cv2.GaussianBlur(tb, (0, 0), sigmaX=sig)
            ng = cv2.GaussianBlur(ng, (0, 0), sigmaX=sig)
            nb = cv2.GaussianBlur(nb, (0, 0), sigmaX=sig)
        x = build_gridres_6ch(tg, tb, ng, nb)
        if self.rng.random() < 0.5:
            x = x[:, ::-1].copy()
        if self.rng.random() < 0.5:
            x = x[::-1, :].copy()
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.tensor(float(y), dtype=torch.float32)


class GridResValDS(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        tg, tb, ng, nb, y = self.items[idx]
        x = build_gridres_6ch(tg, tb, ng, nb)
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
    BS = 64
    n_imgs = 0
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
        gray = invert_inferno_fast(im)
        gps, bps, boxes, valid_idxs = [], [], [], []
        for idx, o in enumerate(objs):
            if o.get("label") not in ("hotspot", "solar_panel") or len(o.get("points", [])) < 3:
                continue
            gp, bp, bx = extract_panel_patch(gray, im, o["points"])
            gps.append(gp); bps.append(bp); boxes.append(bx); valid_idxs.append(idx)

        crops = []
        for i in range(len(valid_idxs)):
            cx, cy, bw, bh = boxes[i]
            nbrs = []
            for j, (nx, ny, _, _) in enumerate(boxes):
                if j == i:
                    continue
                dx, dy = abs(nx - cx), abs(ny - cy)
                if (dx < 1.8 * bw and dy < 0.45 * bh) or (dy < 1.6 * bh and dx < 0.45 * bw):
                    nbrs.append((dx + dy, j))
            nbrs.sort()
            nbr_idxs = [j for _, j in nbrs[:4]]
            if nbr_idxs:
                ng = np.median(np.stack([gps[j] for j in nbr_idxs], axis=0), axis=0).astype(np.uint8)
                nb = np.median(np.stack([bps[j] for j in nbr_idxs], axis=0), axis=0).astype(np.uint8)
            else:
                ng = cv2.GaussianBlur(gps[i], (15, 15), 5.0)
                nb = cv2.GaussianBlur(bps[i], (15, 15), 5.0)
            crops.append(build_gridres_6ch(gps[i], bps[i], ng, nb).transpose(2, 0, 1))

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
        out_map[fn] = [{"idx": i, "s12": round(float(sc), 4)} for i, sc in zip(valid_idxs, scores)]
    OUT_SCORES.write_text(json.dumps(out_map), encoding="utf-8")
    print(f"Scored {n_imgs} color IR test images with v12 Grid-Residual in {time.time()-t0:.1f}s -> {OUT_SCORES}", flush=True)


def main():
    t0 = time.time()
    tr_pos, tr_neg, val_all = load_all_pvhsd_in_ram()
    tr_ds = GridResTrainDS(tr_pos, tr_neg, n_neg_per_ep=28000, seed=42)
    val_loader = DataLoader(GridResValDS(val_all), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    backbone = "caformer_b36.sail_in22k_ft_in1k_384"
    model = timm.create_model(backbone, pretrained=True, in_chans=6, num_classes=1).cuda()
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=2e-2)
    epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)
    loss_fn = nn.BCEWithLogitsLoss()

    best_ap = -1.0
    save_p = BEST_DIR / "v12_gridres_caformer.pt"
    for ep in range(1, epochs + 1):
        tr_ds.resample(ep)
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
        r = eval_cls(ema, val_loader)
        print(f"[v12_gridres_caformer] ep={ep:02d}/{epochs} loss={loss_sum/nb:.4f} | PV_val(600seq) AP={r['ap']:.4f} F1={r['f1']:.4f} (P={r['p']:.3f}, R={r['r']:.3f}, thr={r['thr']:.2f}) ({time.time()-t0:.0f}s)", flush=True)
        if r["ap"] > best_ap:
            best_ap = r["ap"]
            torch.save({"model": ema.state_dict(), "val": r, "ep": ep}, save_p)

    ckpt = torch.load(save_p, map_location="cpu", weights_only=False)
    ema.load_state_dict(ckpt["model"])
    OUT_REPORT.write_text(json.dumps({"best_ep": ckpt["ep"], "val": ckpt["val"]}, indent=2), encoding="utf-8")
    score_test_color_ir(ema)
    print(f"==> V12 COMPLETE! best_ap={best_ap:.4f} saved to {save_p}", flush=True)


if __name__ == "__main__":
    main()
