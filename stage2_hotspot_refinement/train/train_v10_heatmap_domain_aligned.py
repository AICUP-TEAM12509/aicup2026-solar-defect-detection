import argparse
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/mnt/data/gemma4-hotspot")
from goal_vision_sweep import BEST_DIR, DATA_ROOT, FOLD0_GROUPS, GROUPS_CSV, TRAIN_IR, average_precision, best_f1
from goal_vision_sweep_r2 import update_ema
from train_v6_physics_compliant import invert_inferno_bgr_gpu, make_physics_3ch

PVHSD_RAW = Path("/tmp/pvhsd2025")
PVHSD_MASKED = Path("/tmp/pvhsd2025_masked")
TEST_ROOT = DATA_ROOT / "9_30_test_set"
GDL_DEL195 = Path("/tmp/goal_work/gdl_del195.json")
OUT_SCORES = Path("/mnt/data/gemma4-hotspot/test_ir_v10_heatmap_scores.json")
OUT_REPORT = Path("/mnt/data/gemma4-hotspot/v10_val_report.json")

H_IN, W_IN = 640, 800
H_RAW, W_RAW = 512, 640

ARCH_MAP = {
    "convnextv2": "convnextv2_base.fcmae_ft_in22k_in1k_384",
    "caformer": "caformer_b36.sail_in22k_ft_in1k_384",
}


def build_6ch(bgr, gray_lut, out_w=W_IN, out_h=H_IN):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    phys = make_physics_3ch(gray_lut)  # (H, W, 3) in [-1, 1]
    x = np.concatenate([rgb, phys], axis=-1)
    if x.shape[0] != out_h or x.shape[1] != out_w:
        x = cv2.resize(x, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return x


def make_gaussian_heatmap(centers, radii, h_out, w_out):
    hm = np.zeros((h_out, w_out), dtype=np.float32)
    if not centers:
        return hm
    yy, xx = np.ogrid[:h_out, :w_out]
    for (cx, cy), r in zip(centers, radii):
        if cx < 0 or cx >= w_out or cy < 0 or cy >= h_out:
            continue
        sig = max(2.2, min(9.5, r * 0.45))
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig * sig))
        np.maximum(hm, g, out=hm)
    return hm


def degrade_highalt_img(bgr, gray, scale=0.70, blur_sigma=0.55, jpeg_q=75, dx=0, dy=0):
    """Simulate test/IR high-altitude (0.70x -> ~36x60px panels) + lens blur + JPEG compression."""
    h, w = bgr.shape[:2]
    nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    b_s = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    g_s = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0.1:
        b_s = cv2.GaussianBlur(b_s, (0, 0), sigmaX=blur_sigma)
        g_s = cv2.GaussianBlur(g_s, (0, 0), sigmaX=blur_sigma)
    if jpeg_q is not None and jpeg_q < 98:
        ok, buf = cv2.imencode(".jpg", b_s, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_q)])
        if ok:
            b_s = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        ok2, buf2 = cv2.imencode(".jpg", g_s, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_q)])
        if ok2:
            g_s = cv2.imdecode(buf2, cv2.IMREAD_GRAYSCALE)
    cb = np.zeros((h, w, 3), dtype=np.uint8)
    cg = np.zeros((h, w), dtype=np.uint8)
    y2 = min(h, dy + nh)
    x2 = min(w, dx + nw)
    cb[dy:y2, dx:x2] = b_s[: y2 - dy, : x2 - dx]
    cg[dy:y2, dx:x2] = g_s[: y2 - dy, : x2 - dx]
    return cb, cg


class HeatmapNet(nn.Module):
    """High-resolution Stride-2 FPN/U-Net Heatmap Detector supporting ConvNeXtV2 & CAFormer-B36."""

    def __init__(self, backbone="convnextv2_base.fcmae_ft_in22k_in1k_384", in_chans=6):
        super().__init__()
        self.enc = timm.create_model(backbone, pretrained=True, features_only=True, in_chans=in_chans)
        self.chs = self.enc.feature_info.channels()  # [C0(s4), C1(s8), C2(s16), C3(s32)]
        self.stem_s2 = nn.Sequential(
            nn.Conv2d(in_chans, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        d = 192
        self.lat3 = nn.Conv2d(self.chs[3], d, 1)
        self.lat2 = nn.Conv2d(self.chs[2], d, 1)
        self.lat1 = nn.Conv2d(self.chs[1], d, 1)
        self.lat0 = nn.Conv2d(self.chs[0], d, 1)
        self.smooth2 = nn.Sequential(nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.GELU())
        self.smooth1 = nn.Sequential(nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.GELU())
        self.smooth0 = nn.Sequential(nn.Conv2d(d, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.fuse_s2 = nn.Sequential(
            nn.Conv2d(128 + 64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )
        nn.init.constant_(self.fuse_s2[-1].bias, -2.5)

    def _to_nchw(self, f, c_exp):
        if f.ndim == 4 and f.shape[1] != c_exp and f.shape[-1] == c_exp:
            return f.permute(0, 3, 1, 2).contiguous()
        return f

    def forward(self, x):
        s2 = self.stem_s2(x)
        feats = self.enc(x)
        f0, f1, f2, f3 = [self._to_nchw(f, c) for f, c in zip(feats, self.chs)]
        p3 = self.lat3(f3)
        p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False))
        p0 = self.smooth0(self.lat0(f0) + F.interpolate(p1, size=f0.shape[-2:], mode="bilinear", align_corners=False))
        u2 = F.interpolate(p0, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse_s2(torch.cat([u2, s2], dim=1))


def centernet_focal_loss_fp32(logits, target):
    """Numerically rock-solid float32 CenterNet penalty-reduced focal loss (zero NaN risk)."""
    logits = logits.float().clamp(-20.0, 20.0)
    target = target.float()
    prob = torch.sigmoid(logits)
    log_p = F.logsigmoid(logits)
    log_1mp = F.logsigmoid(-logits)
    pos_mask = (target >= 0.95).float()
    neg_mask = 1.0 - pos_mask
    neg_weights = torch.pow((1.0 - target).clamp(min=0.0), 4.0)
    pos_loss = -log_p * torch.pow(1.0 - prob, 2.0) * pos_mask
    neg_loss = -log_1mp * torch.pow(prob, 2.0) * neg_weights * neg_mask
    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def load_pvhsd_frames():
    meta = json.loads((PVHSD_MASKED / "panels_meta.json").read_text(encoding="utf-8"))
    tr_recs, val_recs = [], []
    for stem, rec in sorted(meta.items()):
        lbl_p = PVHSD_RAW / "train/labels" / f"{stem}.txt"
        if not lbl_p.exists():
            lbl_p = PVHSD_RAW / "valid/labels" / f"{stem}.txt"
        centers_raw, radii_raw = [], []
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                ps = line.strip().split()
                if len(ps) >= 5:
                    cx, cy, bw, bh = float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])
                    centers_raw.append((cx * W_RAW, cy * H_RAW))
                    radii_raw.append(0.5 * (bw * W_RAW + bh * H_RAW))
        item = {
            "source": "pvhsd",
            "stem": stem,
            "img_p": str(PVHSD_MASKED / "images" / f"{stem}.jpg"),
            "gray_p": str(PVHSD_MASKED / "gray_lut" / f"{stem}.png"),
            "centers_raw": centers_raw,
            "radii_raw": radii_raw,
            "panels": rec["panels"],
        }
        if rec["split"] == "val":
            val_recs.append(item)
        else:
            tr_recs.append(item)
    print(f"Loaded PV-HSD frames: train={len(tr_recs)}, val={len(val_recs)}", flush=True)
    return tr_recs, val_recs


def prepare_official_train_ir_cache():
    """Prepare official train/IR (1,046 gray imgs -> INFERNO LUT + masked background) in /tmp/official_ir_inferno/."""
    cache_dir = Path("/tmp/official_ir_inferno")
    meta_p = cache_dir / "meta.json"
    if meta_p.exists():
        recs = json.loads(meta_p.read_text(encoding="utf-8"))
        print(f"Loaded cached official train/IR (INFERNO): {len(recs)} imgs", flush=True)
        return recs

    (cache_dir / "images").mkdir(parents=True, exist_ok=True)
    (cache_dir / "gray").mkdir(parents=True, exist_ok=True)
    img_dir = TRAIN_IR / "image"
    lbl_dir = TRAIN_IR / "label"
    recs = []
    for lp in sorted(lbl_dir.glob("*.json")):
        stem = lp.stem
        ip = img_dir / f"{stem}.jpg"
        if not ip.exists():
            continue
        im = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        h, w = im.shape[:2]
        if (h, w) != (H_RAW, W_RAW):
            im = cv2.resize(im, (W_RAW, H_RAW), interpolation=cv2.INTER_LINEAR)
            sx, sy = W_RAW / float(w), H_RAW / float(h)
        else:
            sx, sy = 1.0, 1.0
        d = json.loads(lp.read_text(encoding="utf-8"))
        shapes = d.get("shapes", [])
        mask = np.zeros((H_RAW, W_RAW), dtype=np.uint8)
        centers_raw, radii_raw = [], []
        n_pos = 0
        for s in shapes:
            lb = s.get("label")
            if lb not in ("solar_panel", "hotspot"):
                continue
            pts = np.asarray(s.get("points", []), dtype=np.float32)
            if len(pts) < 3:
                continue
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            ipts = np.round(pts).astype(np.int32)
            cv2.fillPoly(mask, [ipts], 255)
            if lb == "hotspot":
                n_pos += 1
                pm = np.zeros((H_RAW, W_RAW), dtype=np.uint8)
                cv2.fillPoly(pm, [ipts], 1)
                ys, xs = np.where(pm > 0)
                if len(ys) > 0:
                    vals = im[ys, xs]
                    # Center on top-1% hottest pixels inside the hotspot polygon
                    thr = np.percentile(vals, 98)
                    hot = vals >= thr
                    cx = float(xs[hot].mean())
                    cy = float(ys[hot].mean())
                    bw = float(pts[:, 0].max() - pts[:, 0].min())
                    bh = float(pts[:, 1].max() - pts[:, 1].min())
                    r = min(18.0, max(5.0, 0.22 * 0.5 * (bw + bh)))
                    centers_raw.append((cx, cy))
                    radii_raw.append(r)
        # Mask background to black to match PV-HSD masked domain
        g_masked = np.where(mask > 0, im, 0).astype(np.uint8)
        bgr_inf = cv2.applyColorMap(g_masked, cv2.COLORMAP_INFERNO)
        bgr_inf[mask == 0] = 0
        out_img = str(cache_dir / "images" / f"{stem}.jpg")
        out_g = str(cache_dir / "gray" / f"{stem}.png")
        cv2.imwrite(out_img, bgr_inf, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(out_g, g_masked)
        recs.append({
            "source": "official_ir",
            "stem": stem,
            "img_p": out_img,
            "gray_p": out_g,
            "centers_raw": centers_raw,
            "radii_raw": radii_raw,
            "n_pos": n_pos,
        })
    meta_p.write_text(json.dumps(recs), encoding="utf-8")
    print(f"Prepared official train/IR (INFERNO) cache: {len(recs)} imgs, total_pos={sum(r['n_pos'] for r in recs)}", flush=True)
    return recs


class DomainAlignedTrainDS(Dataset):
    """Domain-aligned training dataset: 2x2 Mosaic + 0.60x~0.95x high-alt scale + blur/JPEG + thermal gain jitter + official train/IR."""

    def __init__(self, pvhsd_tr, official_ir_tr, seed=42):
        # Mix PV-HSD (3425) + official train/IR (1046, oversampling positive-hotspot official imgs 2x)
        self.recs = list(pvhsd_tr)
        for r in official_ir_tr:
            self.recs.append(r)
            if r.get("n_pos", 0) > 0:
                self.recs.append(r)
        self.pvhsd_len = len(pvhsd_tr)
        self.rng = random.Random(seed)
        print(f"DomainAlignedTrainDS total samples/epoch: {len(self.recs)} (PV-HSD={len(pvhsd_tr)}, OfficialIR_weighted={len(self.recs)-len(pvhsd_tr)})", flush=True)

    def __len__(self):
        return len(self.recs)

    def _load_raw(self, r):
        bgr = cv2.imread(r["img_p"])
        g = cv2.imread(r["gray_p"], cv2.IMREAD_GRAYSCALE)
        return bgr, g, list(r["centers_raw"]), list(r["radii_raw"])

    def _make_mosaic(self, idx):
        """2x2 Mosaic: packs 4 frames into 640x512 -> synthesizes 80-120 panels/frame at ~30x50px!"""
        idxs = [idx] + [self.rng.randrange(self.pvhsd_len) for _ in range(3)]
        cb = np.zeros((H_RAW, W_RAW, 3), dtype=np.uint8)
        cg = np.zeros((H_RAW, W_RAW), dtype=np.uint8)
        centers, radii = [], []
        hw, hh = W_RAW // 2, H_RAW // 2
        slots = [(0, 0), (hw, 0), (0, hh), (hw, hh)]
        for k, (ox, oy) in zip(idxs, slots):
            bgr, g, cs, rs = self._load_raw(self.recs[k])
            if self.rng.random() < 0.5:
                bgr = bgr[:, ::-1].copy(); g = g[:, ::-1].copy()
                cs = [(W_RAW - 1 - cx, cy) for cx, cy in cs]
            b_s = cv2.resize(bgr, (hw, hh), interpolation=cv2.INTER_AREA)
            g_s = cv2.resize(g, (hw, hh), interpolation=cv2.INTER_AREA)
            cb[oy : oy + hh, ox : ox + hw] = b_s
            cg[oy : oy + hh, ox : ox + hw] = g_s
            for (cx, cy), r in zip(cs, rs):
                centers.append((cx * 0.5 + ox, cy * 0.5 + oy))
                radii.append(r * 0.5)
        return cb, cg, centers, radii

    def __getitem__(self, idx):
        p = self.rng.random()
        if p < 0.30:
            bgr, g, centers, radii = self._make_mosaic(idx)
        elif p < 0.80:
            bgr, g, centers, radii = self._load_raw(self.recs[idx])
            sc = self.rng.uniform(0.60, 0.90)
            nh, nw = int(round(H_RAW * sc)), int(round(W_RAW * sc))
            dx = self.rng.randint(0, max(0, W_RAW - nw))
            dy = self.rng.randint(0, max(0, H_RAW - nh))
            blur = self.rng.uniform(0.0, 0.85) if self.rng.random() < 0.65 else 0.0
            jq = self.rng.randint(58, 88) if self.rng.random() < 0.65 else 99
            bgr, g = degrade_highalt_img(bgr, g, scale=sc, blur_sigma=blur, jpeg_q=jq, dx=dx, dy=dy)
            centers = [(cx * sc + dx, cy * sc + dy) for cx, cy in centers]
            radii = [r * sc for r in radii]
        else:
            bgr, g, centers, radii = self._load_raw(self.recs[idx])
            if self.rng.random() < 0.4:
                bgr, g = degrade_highalt_img(bgr, g, scale=1.0, blur_sigma=self.rng.uniform(0.2, 0.7), jpeg_q=self.rng.randint(60, 90))

        # Thermal auto-gain / gamma / contrast jitter BEFORE building physics channels
        if self.rng.random() < 0.65:
            gamma = self.rng.uniform(0.82, 1.22)
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
            g = cv2.LUT(g, lut)
            alpha = self.rng.uniform(0.85, 1.15)
            beta = self.rng.uniform(-14.0, 14.0)
            bgr = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        x = build_6ch(bgr, g)  # (640, 800, 6)
        sx, sy = (W_IN // 2) / float(W_RAW), (H_IN // 2) / float(H_RAW)
        c_hm = [(cx * sx, cy * sy) for cx, cy in centers]
        r_hm = [r * 0.5 * (sx + sy) for r in radii]
        hm = make_gaussian_heatmap(c_hm, r_hm, H_IN // 2, W_IN // 2)

        if self.rng.random() < 0.5:
            x = x[:, ::-1].copy()
            hm = hm[:, ::-1].copy()
        if self.rng.random() < 0.5:
            x = x[::-1, :].copy()
            hm = hm[::-1, :].copy()
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(hm).unsqueeze(0)


class ValDS(Dataset):
    def __init__(self, recs, highalt=False):
        self.recs = recs
        self.highalt = highalt

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, idx):
        r = self.recs[idx]
        bgr = cv2.imread(r["img_p"])
        g = cv2.imread(r["gray_p"], cv2.IMREAD_GRAYSCALE)
        if self.highalt:
            bgr, g = degrade_highalt_img(bgr, g, scale=0.70, blur_sigma=0.55, jpeg_q=75, dx=0, dy=0)
        x = build_6ch(bgr, g)
        return torch.from_numpy(x.transpose(2, 0, 1)), idx


def infer_full_and_tiles_single(models, bgr, g, use_tile_tta=True):
    """Run full-frame (800x640, HFlip TTA) + optional 1.4x 2x2 overlapping tiles TTA across ensemble."""
    x_full = build_6ch(bgr, g)
    bx = torch.from_numpy(x_full.transpose(2, 0, 1)).unsqueeze(0).cuda()
    hm_full = None
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for m in models:
            o1 = m(bx).float()
            o2 = torch.flip(m(torch.flip(bx, dims=[3])).float(), dims=[3])
            o = 0.5 * (o1 + o2)
            hm_full = o if hm_full is None else (hm_full + o)
    hm_full = (hm_full / len(models)).squeeze().cpu().numpy()  # (320, 400)
    if not use_tile_tta:
        return hm_full

    # 1.4x zoom-in: 4 overlapping tiles of size (448x358) from 640x512 -> resized to 800x640
    h_raw, w_raw = bgr.shape[:2]
    tw, th = int(round(w_raw * 0.70)), int(round(h_raw * 0.70))  # 448, 358
    coords = [
        (0, 0),
        (w_raw - tw, 0),
        (0, h_raw - th),
        (w_raw - tw, h_raw - th),
    ]
    h_hm, w_hm = hm_full.shape
    sx, sy = w_hm / float(w_raw), h_hm / float(h_raw)
    acc = np.zeros((h_hm, w_hm), dtype=np.float32)
    cnt = np.zeros((h_hm, w_hm), dtype=np.float32)
    batch_x = []
    for ox, oy in coords:
        bt = bgr[oy : oy + th, ox : ox + tw]
        gt = g[oy : oy + th, ox : ox + tw]
        batch_x.append(build_6ch(bt, gt).transpose(2, 0, 1))
    bt_t = torch.from_numpy(np.stack(batch_x, axis=0)).cuda()
    hm_tiles = None
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for m in models:
            o1 = m(bt_t).float()
            o2 = torch.flip(m(torch.flip(bt_t, dims=[3])).float(), dims=[3])
            o = 0.5 * (o1 + o2)
            hm_tiles = o if hm_tiles is None else (hm_tiles + o)
    hm_tiles = (hm_tiles / len(models)).squeeze(1).cpu().numpy()  # (4, 320, 400)
    for (ox, oy), ht in zip(coords, hm_tiles):
        x1 = int(round(ox * sx))
        y1 = int(round(oy * sy))
        x2 = int(round((ox + tw) * sx))
        y2 = int(round((oy + th) * sy))
        ht_r = cv2.resize(ht, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        acc[y1:y2, x1:x2] += ht_r
        cnt[y1:y2, x1:x2] += 1.0
    hm_tile_stitched = acc / np.maximum(cnt, 1.0)
    return 0.5 * hm_full + 0.5 * hm_tile_stitched


@torch.no_grad()
def eval_val(models, val_recs, highalt=False, batch_size=16, use_tile_tta=False):
    for m in models:
        m.eval()
    ys, ss = [], []
    scale = 0.70 if highalt else 1.0
    sx, sy = (W_IN // 2) / float(W_RAW), (H_IN // 2) / float(H_RAW)

    if use_tile_tta:
        for r in val_recs:
            bgr = cv2.imread(r["img_p"])
            g = cv2.imread(r["gray_p"], cv2.IMREAD_GRAYSCALE)
            if highalt:
                bgr, g = degrade_highalt_img(bgr, g, scale=0.70, blur_sigma=0.55, jpeg_q=75, dx=0, dy=0)
            hm = infer_full_and_tiles_single(models, bgr, g, use_tile_tta=True)
            h_hm, w_hm = hm.shape
            for p in r["panels"]:
                pts = np.asarray(p["pts"], dtype=np.float32) * scale
                pts_s = np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=-1)
                x1 = max(0, int(pts_s[:, 0].min())); y1 = max(0, int(pts_s[:, 1].min()))
                x2 = min(w_hm, int(pts_s[:, 0].max()) + 1); y2 = min(h_hm, int(pts_s[:, 1].max()) + 1)
                if x2 <= x1 or y2 <= y1:
                    ss.append(-10.0); ys.append(int(p["y"])); continue
                sub = hm[y1:y2, x1:x2]
                mm = np.zeros(sub.shape, dtype=np.uint8)
                cv2.fillPoly(mm, [np.round(pts_s - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)], 1)
                vals = sub[mm > 0]
                ss.append(float(vals.max()) if len(vals) > 0 else float(sub.max()))
                ys.append(int(p["y"]))
    else:
        loader = DataLoader(ValDS(val_recs, highalt=highalt), batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        for bx, idxs in loader:
            bx = bx.cuda(non_blocking=True)
            logits = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for m in models:
                    o1 = m(bx).float()
                    o2 = torch.flip(m(torch.flip(bx, dims=[3])).float(), dims=[3])
                    o = 0.5 * (o1 + o2)
                    logits = o if logits is None else (logits + o)
            hms = (logits / len(models)).squeeze(1).cpu().numpy()
            for hm, idx in zip(hms, idxs.numpy()):
                r = val_recs[idx]
                h_hm, w_hm = hm.shape
                for p in r["panels"]:
                    pts = np.asarray(p["pts"], dtype=np.float32) * scale
                    pts_s = np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=-1)
                    x1 = max(0, int(pts_s[:, 0].min())); y1 = max(0, int(pts_s[:, 1].min()))
                    x2 = min(w_hm, int(pts_s[:, 0].max()) + 1); y2 = min(h_hm, int(pts_s[:, 1].max()) + 1)
                    if x2 <= x1 or y2 <= y1:
                        ss.append(-10.0); ys.append(int(p["y"])); continue
                    sub = hm[y1:y2, x1:x2]
                    mm = np.zeros(sub.shape, dtype=np.uint8)
                    cv2.fillPoly(mm, [np.round(pts_s - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)], 1)
                    vals = sub[mm > 0]
                    ss.append(float(vals.max()) if len(vals) > 0 else float(sub.max()))
                    ys.append(int(p["y"]))

    y = np.asarray(ys, dtype=np.int32)
    s = np.asarray(ss, dtype=np.float64)
    ap = average_precision(y, s)
    f1, p, r, thr = best_f1(y, s)
    return {"ap": round(float(ap), 4), "f1": round(float(f1), 4), "p": round(float(p), 4), "r": round(float(r), 4), "thr": round(float(thr), 3)}


def score_test_gdl_del195(models, model_names):
    """Score exact polygons of gdl_del195.json on all 200 color IR test images with full + 1.4x tile TTA."""
    t0 = time.time()
    gdl = json.loads(GDL_DEL195.read_text(encoding="utf-8"))
    sx, sy = (W_IN // 2) / float(W_RAW), (H_IN // 2) / float(H_RAW)
    out_map = {}
    n_color = 0
    for k, objs in sorted(gdl.items()):
        if not k.startswith("test/IR/"):
            continue
        im = cv2.imread(str(TEST_ROOT / k))
        if im is None:
            continue
        diff = int(np.abs(im[:, :, 0].astype(int) - im[:, :, 1].astype(int)).max() + np.abs(im[:, :, 1].astype(int) - im[:, :, 2].astype(int)).max())
        is_pal = diff > 3
        if not is_pal:
            continue
        n_color += 1
        g = invert_inferno_bgr_gpu(im)
        # Compute individual model scores + ensemble (full + 1.4x tile TTA)
        hm_each = [infer_full_and_tiles_single([m], im, g, use_tile_tta=True) for m in models]
        hm_ens = sum(hm_each) / len(hm_each)
        hm_full_only = infer_full_and_tiles_single(models, im, g, use_tile_tta=False)
        h_hm, w_hm = hm_ens.shape
        arr = []
        for idx_o, o in enumerate(objs):
            pts = np.asarray(o.get("points", []), dtype=np.float32)
            if len(pts) < 3:
                arr.append({"idx": idx_o, "label": o.get("label"), "hm_ens": -10.0, "hm_full": -10.0, "hm_p95": -10.0, "each": [-10.0] * len(models)})
                continue
            pts_s = np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=-1)
            x1 = max(0, int(pts_s[:, 0].min())); y1 = max(0, int(pts_s[:, 1].min()))
            x2 = min(w_hm, int(pts_s[:, 0].max()) + 1); y2 = min(h_hm, int(pts_s[:, 1].max()) + 1)
            if x2 <= x1 or y2 <= y1:
                arr.append({"idx": idx_o, "label": o.get("label"), "hm_ens": -10.0, "hm_full": -10.0, "hm_p95": -10.0, "each": [-10.0] * len(models)})
                continue
            mm = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            cv2.fillPoly(mm, [np.round(pts_s - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)], 1)
            mask_bool = mm > 0
            def pool_hm(hm):
                sub = hm[y1:y2, x1:x2]
                vals = sub[mask_bool]
                if len(vals) == 0:
                    vals = sub.ravel()
                return float(vals.max()), float(np.percentile(vals, 95))
            ens_max, ens_p95 = pool_hm(hm_ens)
            full_max, _ = pool_hm(hm_full_only)
            each_max = [round(pool_hm(h_i)[0], 4) for h_i in hm_each]
            arr.append({
                "idx": idx_o,
                "label": o.get("label"),
                "hm_ens": round(ens_max, 4),
                "hm_full": round(full_max, 4),
                "hm_p95": round(ens_p95, 4),
                "each": each_max,
            })
        out_map[k] = arr
    OUT_SCORES.write_text(json.dumps({"models": model_names, "scores": out_map}), encoding="utf-8")
    print(f"Scored {n_color} test color IR images (gdl_del195 exact polygons) in {time.time()-t0:.1f}s -> {OUT_SCORES}", flush=True)


def train_arch(arch, epochs=16, bs=8, lr=8e-5):
    t0 = time.time()
    tr_recs, val_recs = load_pvhsd_frames()
    off_recs = prepare_official_train_ir_cache()
    tr_ds = DomainAlignedTrainDS(tr_recs, off_recs, seed=42 if arch == "convnextv2" else 137)
    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    backbone = ARCH_MAP[arch]
    print(f"\n=== Training v10 [{arch}] ({backbone}) epochs={epochs} bs={bs} lr={lr} ===", flush=True)
    model = HeatmapNet(backbone, in_chans=6).cuda()
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)

    best_score = -1.0
    save_p = BEST_DIR / f"v10_hm_{arch}.pt"
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, nb = 0.0, 0
        for bx, bh in tr_loader:
            bx = bx.cuda(non_blocking=True)
            bh = bh.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(bx)
            # Compute focal loss strictly in FP32 outside autocast!
            loss = centernet_focal_loss_fp32(logits, bh)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            update_ema(ema, model, 0.99)
            loss_sum += float(loss.item())
            nb += 1
        sched.step()
        res_clean = eval_val([ema], val_recs, highalt=False, batch_size=8)
        res_deg = eval_val([ema], val_recs, highalt=True, batch_size=8)
        comb = 0.5 * res_clean["ap"] + 0.5 * res_deg["ap"]
        print(
            f"[v10_{arch}] ep={ep:02d}/{epochs} loss={loss_sum/nb:.4f} | "
            f"clean AP={res_clean['ap']:.4f} F1={res_clean['f1']:.4f} (R={res_clean['r']:.3f}) | "
            f"highalt_0.7x AP={res_deg['ap']:.4f} F1={res_deg['f1']:.4f} (R={res_deg['r']:.3f}) | "
            f"comb={comb:.4f} ({time.time()-t0:.0f}s)",
            flush=True,
        )
        if comb > best_score:
            best_score = comb
            torch.save({"arch": arch, "backbone": backbone, "model": ema.state_dict(), "clean": res_clean, "highalt": res_deg, "ep": ep}, save_p)
    print(f"==> BEST v10_{arch} comb_AP={best_score:.4f} saved to {save_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval_v9", "train", "eval_ens_and_infer"], required=True)
    ap.add_argument("--arch", choices=["convnextv2", "caformer"], default="convnextv2")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-5)
    args = ap.parse_args()

    if args.mode == "eval_v9":
        _, val_recs = load_pvhsd_frames()
        m = HeatmapNet(ARCH_MAP["convnextv2"], in_chans=6).cuda()
        ckpt = torch.load(BEST_DIR / "v9_heatmap_highres_v2.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model"])
        r_clean = eval_val([m], val_recs, highalt=False, use_tile_tta=False)
        r_deg = eval_val([m], val_recs, highalt=True, use_tile_tta=False)
        r_deg_tta = eval_val([m], val_recs, highalt=True, use_tile_tta=True)
        print(f"[v9 BASELINE] clean       : {r_clean}", flush=True)
        print(f"[v9 BASELINE] highalt_0.7x: {r_deg}", flush=True)
        print(f"[v9 BASELINE] highalt+TTA : {r_deg_tta}", flush=True)
        rep = {"v9_baseline": {"clean": r_clean, "highalt": r_deg, "highalt_tta": r_deg_tta}}
        OUT_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    elif args.mode == "train":
        train_arch(args.arch, epochs=args.epochs, bs=args.bs, lr=args.lr)

    elif args.mode == "eval_ens_and_infer":
        _, val_recs = load_pvhsd_frames()
        rep = json.loads(OUT_REPORT.read_text(encoding="utf-8")) if OUT_REPORT.exists() else {}
        models, names = [], []
        for arch in ["convnextv2", "caformer"]:
            p = BEST_DIR / f"v10_hm_{arch}.pt"
            if not p.exists():
                continue
            m = HeatmapNet(ARCH_MAP[arch], in_chans=6).cuda()
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            m.load_state_dict(ckpt["model"])
            m.eval()
            r_clean = eval_val([m], val_recs, highalt=False, use_tile_tta=False)
            r_deg = eval_val([m], val_recs, highalt=True, use_tile_tta=False)
            r_deg_tta = eval_val([m], val_recs, highalt=True, use_tile_tta=True)
            print(f"[v10_{arch}] clean={r_clean} | highalt={r_deg} | highalt+TTA={r_deg_tta}", flush=True)
            rep[f"v10_{arch}"] = {"clean": r_clean, "highalt": r_deg, "highalt_tta": r_deg_tta, "best_ep": ckpt.get("ep")}
            models.append(m)
            names.append(f"v10_{arch}")
        if len(models) >= 2:
            r_clean = eval_val(models, val_recs, highalt=False, use_tile_tta=False)
            r_deg = eval_val(models, val_recs, highalt=True, use_tile_tta=False)
            r_deg_tta = eval_val(models, val_recs, highalt=True, use_tile_tta=True)
            print(f"[v10_ENSEMBLE] clean={r_clean} | highalt={r_deg} | highalt+TTA={r_deg_tta}", flush=True)
            rep["v10_ensemble"] = {"clean": r_clean, "highalt": r_deg, "highalt_tta": r_deg_tta}
        OUT_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        score_test_gdl_del195(models, names)


if __name__ == "__main__":
    main()
