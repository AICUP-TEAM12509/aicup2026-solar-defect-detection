import copy, csv, json, os, random, sys, time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TORCH_HOME", "/tmp/goal_work/torch_cache")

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
IR_PANELS = Path("/tmp/goal_work/test_ir_panels_y26.json")
OUT_SCORES = Path("/mnt/data/gemma4-hotspot/test_ir_v9_heatmap_scores.json")

H_IN, W_IN = 640, 800   # 1.25x upscaled 5:4 full-frame!

def build_6ch(bgr, gray_lut):
    """6-ch full-frame input: RGB(3) + Physics(linear_gray, local_residual, grad_mag)(3)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    phys = make_physics_3ch(gray_lut)  # (H, W, 3) in [-1, 1]
    x = np.concatenate([rgb, phys], axis=-1)  # (H, W, 6)
    x = cv2.resize(x, (W_IN, H_IN), interpolation=cv2.INTER_LINEAR)
    return x

def make_gaussian_heatmap(centers, radii, h_out, w_out):
    hm = np.zeros((h_out, w_out), dtype=np.float32)
    if not centers:
        return hm
    yy, xx = np.ogrid[:h_out, :w_out]
    for (cx, cy), r in zip(centers, radii):
        sig = max(2.5, min(10.0, r * 0.45))
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig * sig))
        np.maximum(hm, g, out=hm)
    return hm

class HeatmapNet(nn.Module):
    """High-resolution Stride-2/Stride-4 FPN/U-Net Heatmap Detector on top of CAFormer-B36 or ConvNeXtV2-Base."""
    def __init__(self, backbone="convnextv2_base.fcmae_ft_in22k_in1k_384", in_chans=6):
        super().__init__()
        self.enc = timm.create_model(backbone, pretrained=True, features_only=True, in_chans=in_chans)
        chs = self.enc.feature_info.channels()  # [C0(s4), C1(s8), C2(s16), C3(s32)]
        # High-res Stride-2 stem branch directly from 6ch input so 3-5px dots are NEVER lost!
        self.stem_s2 = nn.Sequential(
            nn.Conv2d(in_chans, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.GELU(),
        )
        d = 192
        self.lat3 = nn.Conv2d(chs[3], d, 1)
        self.lat2 = nn.Conv2d(chs[2], d, 1)
        self.lat1 = nn.Conv2d(chs[1], d, 1)
        self.lat0 = nn.Conv2d(chs[0], d, 1)
        self.smooth2 = nn.Sequential(nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.GELU())
        self.smooth1 = nn.Sequential(nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.GELU())
        self.smooth0 = nn.Sequential(nn.Conv2d(d, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.fuse_s2 = nn.Sequential(
            nn.Conv2d(128 + 64, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.GELU(),
            nn.Conv2d(96, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )
        # CenterNet bias init (-2.19 -> p=0.10 initially, stabilizes focal loss)
        nn.init.constant_(self.fuse_s2[-1].bias, -2.5)

    def forward(self, x):
        s2 = self.stem_s2(x)
        f0, f1, f2, f3 = self.enc(x)
        p3 = self.lat3(f3)
        p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False))
        p0 = self.smooth0(self.lat0(f0) + F.interpolate(p1, size=f0.shape[-2:], mode="bilinear", align_corners=False))
        u2 = F.interpolate(p0, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        out_s2 = self.fuse_s2(torch.cat([u2, s2], dim=1))  # (B, 1, H_IN//2, W_IN//2) = (B, 1, 320, 400)
        return out_s2

def centernet_focal_loss(logits, target):
    """Penalty-reduced focal loss (CenterNet / CornerNet) for sharp tiny hotspot heatmaps."""
    prob = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    pos_mask = (target >= 0.95).float()
    neg_mask = 1.0 - pos_mask
    neg_weights = torch.pow(1.0 - target, 4.0)
    pos_loss = -torch.log(prob) * torch.pow(1.0 - prob, 2.0) * pos_mask
    neg_loss = -torch.log(1.0 - prob) * torch.pow(prob, 2.0) * neg_weights * neg_mask
    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos

def load_pvhsd_frames():
    meta = json.loads((PVHSD_MASKED / "panels_meta.json").read_text(encoding="utf-8"))
    tr_recs, val_recs = [], []
    for stem, rec in sorted(meta.items()):
        # Locate raw YOLO label txt for exact hotspot centers & radii
        lbl_p = PVHSD_RAW / "train/labels" / f"{stem}.txt"
        if not lbl_p.exists():
            lbl_p = PVHSD_RAW / "valid/labels" / f"{stem}.txt"
        centers, radii = [], []
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                ps = line.strip().split()
                if len(ps) >= 5:
                    cx, cy, bw, bh = float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])
                    centers.append((cx * (W_IN // 2), cy * (H_IN // 2)))
                    radii.append(0.5 * (bw * (W_IN // 2) + bh * (H_IN // 2)))
        item = {
            "stem": stem,
            "img_p": str(PVHSD_MASKED / "images" / f"{stem}.jpg"),
            "gray_p": str(PVHSD_MASKED / "gray_lut" / f"{stem}.png"),
            "centers": centers,
            "radii": radii,
            "panels": rec["panels"],
        }
        if rec["split"] == "val": val_recs.append(item)
        else: tr_recs.append(item)
    print(f"Loaded PV-HSD full frames: train={len(tr_recs)}, val={len(val_recs)}", flush=True)
    return tr_recs, val_recs

class FullFrameTrainDS(Dataset):
    def __init__(self, recs, seed=42):
        self.recs = recs; self.rng = random.Random(seed)
    def __len__(self): return len(self.recs)
    def __getitem__(self, idx):
        r = self.recs[idx]
        bgr = cv2.imread(r["img_p"])
        g = cv2.imread(r["gray_p"], cv2.IMREAD_GRAYSCALE)
        x = build_6ch(bgr, g)  # (H_IN, W_IN, 6)
        hm = make_gaussian_heatmap(r["centers"], r["radii"], H_IN // 2, W_IN // 2)
        if self.rng.random() < 0.5:
            x = x[:, ::-1].copy(); hm = hm[:, ::-1].copy()
        if self.rng.random() < 0.5:
            x = x[::-1, :].copy(); hm = hm[::-1, :].copy()
        if self.rng.random() < 0.5:
            # mild brightness/contrast jitter on RGB + linear gray
            a = self.rng.uniform(0.90, 1.10); b = self.rng.uniform(-0.08, 0.08)
            x[:, :, :4] = np.clip(x[:, :, :4] * a + b, -1.0, 1.0)
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(hm).unsqueeze(0)

class FullFrameValDS(Dataset):
    def __init__(self, recs):
        self.recs = recs
    def __len__(self): return len(self.recs)
    def __getitem__(self, idx):
        r = self.recs[idx]
        bgr = cv2.imread(r["img_p"])
        g = cv2.imread(r["gray_p"], cv2.IMREAD_GRAYSCALE)
        x = build_6ch(bgr, g)
        return torch.from_numpy(x.transpose(2, 0, 1)), idx

@torch.no_grad()
def eval_pvhsd_panels(model, val_recs, val_loader):
    model.eval()
    ys, ss = [], []
    sx, sy = (W_IN // 2) / 640.0, (H_IN // 2) / 512.0
    for bx, idxs in val_loader:
        bx = bx.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # HFlip TTA for cleaner peak localization
            out1 = model(bx).float()
            out2 = torch.flip(model(torch.flip(bx, dims=[3])).float(), dims=[3])
            logits = 0.5 * (out1 + out2)
        hms = logits.squeeze(1).cpu().numpy()  # (B, 320, 400)
        for hm, idx in zip(hms, idxs.numpy()):
            r = val_recs[idx]
            h_hm, w_hm = hm.shape
            for p in r["panels"]:
                pts = np.asarray(p["pts"], dtype=np.float32)
                pts_s = np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=-1)
                x1 = max(0, int(pts_s[:, 0].min())); y1 = max(0, int(pts_s[:, 1].min()))
                x2 = min(w_hm, int(pts_s[:, 0].max()) + 1); y2 = min(h_hm, int(pts_s[:, 1].max()) + 1)
                if x2 <= x1 or y2 <= y1:
                    ss.append(-10.0); ys.append(int(p["y"])); continue
                sub = hm[y1:y2, x1:x2]
                m = np.zeros(sub.shape, dtype=np.uint8)
                cv2.fillPoly(m, [np.round(pts_s - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)], 1)
                vals = sub[m > 0]
                ss.append(float(vals.max()) if len(vals) > 0 else float(sub.max()))
                ys.append(int(p["y"]))
    y = np.asarray(ys, dtype=np.int32); s = np.asarray(ss, dtype=np.float64)
    ap = average_precision(y, s)
    f1, p, r, thr = best_f1(y, s)
    return {"ap": ap, "f1": f1, "p": p, "r": r, "thr": thr}, s, y

@torch.no_grad()
def score_test_color_ir(model):
    t0 = time.time()
    model.eval()
    panels_map = json.loads(IR_PANELS.read_text(encoding="utf-8"))
    sx, sy = (W_IN // 2) / 640.0, (H_IN // 2) / 512.0
    out_map = {}
    for k, polys in sorted(panels_map.items()):
        if not polys: continue
        im = cv2.imread(str(TEST_ROOT / k))
        diff = int(np.abs(im[:,:,0].astype(int)-im[:,:,1].astype(int)).max() + np.abs(im[:,:,1].astype(int)-im[:,:,2].astype(int)).max())
        is_pal = diff > 3
        g = invert_inferno_bgr_gpu(im) if is_pal else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        bgr_in = im if is_pal else cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
        x = build_6ch(bgr_in, g)
        bx = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1 = model(bx).float()
            o2 = torch.flip(model(torch.flip(bx, dims=[3])).float(), dims=[3])
            hm = (0.5 * (o1 + o2)).squeeze().cpu().numpy()
        h_hm, w_hm = hm.shape
        arr = []
        for p in polys:
            pts = np.asarray(p, dtype=np.float32)
            pts_s = np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=-1)
            x1 = max(0, int(pts_s[:, 0].min())); y1 = max(0, int(pts_s[:, 1].min()))
            x2 = min(w_hm, int(pts_s[:, 0].max()) + 1); y2 = min(h_hm, int(pts_s[:, 1].max()) + 1)
            if x2 <= x1 or y2 <= y1:
                arr.append({"is_pal": is_pal, "hm_max": -10.0, "hm_p95": -10.0})
                continue
            sub = hm[y1:y2, x1:x2]
            m = np.zeros(sub.shape, dtype=np.uint8)
            cv2.fillPoly(m, [np.round(pts_s - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)], 1)
            vals = sub[m > 0]
            if len(vals) == 0: vals = sub.ravel()
            arr.append({"is_pal": is_pal, "hm_max": round(float(vals.max()), 4), "hm_p95": round(float(np.percentile(vals, 95)), 4)})
        out_map[k] = arr
    OUT_SCORES.write_text(json.dumps(out_map), encoding="utf-8")
    print(f"Scored all {len(out_map)} test IR images with v9 High-Res Heatmap in {time.time()-t0:.1f}s -> {OUT_SCORES}", flush=True)

def main():
    t0 = time.time()
    tr_recs, val_recs = load_pvhsd_frames()
    tr_loader = DataLoader(FullFrameTrainDS(tr_recs, seed=42), batch_size=8, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(FullFrameValDS(val_recs), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    model = HeatmapNet("convnextv2_base.fcmae_ft_in22k_in1k_384", in_chans=6).cuda()
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=2e-2)
    epochs = 14
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)

    best_ap = -1.0
    save_p = BEST_DIR / "v9_heatmap_highres_v2.pt"
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, nb = 0.0, 0
        for bx, bh in tr_loader:
            bx = bx.cuda(non_blocking=True); bh = bh.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(bx)
                loss = centernet_focal_loss(logits, bh)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            update_ema(ema, model, 0.99)
            loss_sum += float(loss.item()); nb += 1
        sched.step()
        res, _, _ = eval_pvhsd_panels(ema, val_recs, val_loader)
        print(f"[v9_hm_800x640] ep={ep:02d}/{epochs} loss={loss_sum/nb:.4f} | PV_val(600seq) AP={res['ap']:.4f} F1={res['f1']:.4f} (P={res['p']:.3f}, R={res['r']:.3f}, thr={res['thr']:.2f}) ({time.time()-t0:.0f}s)", flush=True)
        if res["ap"] > best_ap:
            best_ap = res["ap"]
            torch.save({"model": ema.state_dict(), "val": res}, save_p)

    print(f"==> BEST v9 High-Res Heatmap PV_val AP={best_ap:.4f} saved to {save_p}", flush=True)
    ema.load_state_dict(torch.load(save_p, map_location="cpu", weights_only=False)["model"])
    score_test_color_ir(ema)

if __name__ == "__main__":
    main()
