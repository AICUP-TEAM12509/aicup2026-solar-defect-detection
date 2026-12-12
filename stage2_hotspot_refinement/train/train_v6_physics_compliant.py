import copy, csv, json, os, random, sys, time
from pathlib import Path

os.environ.setdefault("TORCH_HOME", "/tmp/goal_work/torch_cache")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/mnt/data/gemma4-hotspot")
from goal_vision_sweep import BEST_DIR, DATA_ROOT, FOLD0_GROUPS, GROUPS_CSV, TRAIN_IR, average_precision, best_f1
from goal_vision_sweep_r2 import build_model, update_ema
from goal_semisup_dinov3_convnext import build_dinov3_convnext_4ch

PVHSD_DIR = Path("/tmp/pvhsd2025_masked")
IMG_SIZE = 320
CTX = 2.1

INF_LUT_T = torch.from_numpy(
    cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.float32)
).cuda()

@torch.no_grad()
def invert_inferno_bgr_gpu(im_bgr):
    h, w, _ = im_bgr.shape
    t = torch.from_numpy(im_bgr.reshape(-1, 3)).cuda().float()
    g = torch.cdist(t, INF_LUT_T).argmin(dim=1).to(torch.uint8).cpu().numpy().reshape(h, w)
    # Preserve exact black background
    bg = (im_bgr.max(axis=-1) <= 3)
    g[bg] = 0
    return g

def make_physics_3ch(gray_u8):
    """Build TP-YOLO-inspired 3-channel physical thermal prior from linear uint8 grayscale:
       ch0: linear thermal intensity [-1, 1]
       ch1: local relative residual (I - median31) clipped [-50, 50] -> [-1, 1]
       ch2: Sobel gradient magnitude clipped [0, 80] -> [-1, 1]
    """
    gf = gray_u8.astype(np.float32)
    ch0 = (gf / 255.0 - 0.5) * 2.0
    med = cv2.medianBlur(gray_u8, 31).astype(np.float32)
    ch1 = np.clip((gf - med) / 50.0, -1.0, 1.0)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    ch2 = np.clip(gmag / 80.0, 0.0, 1.0) * 2.0 - 1.0
    return np.stack([ch0, ch1, ch2], axis=-1)

def crop_physics_sqpad(gray_u8, pts, img_size=IMG_SIZE, ctx=CTX, augment=False, rng=None):
    h, w = gray_u8.shape[:2]
    x1, y1 = pts.min(axis=0); x2, y2 = pts.max(axis=0)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    if augment and rng is not None:
        ctx = ctx * rng.uniform(0.88, 1.15)
        cx += rng.uniform(-0.05, 0.05) * bw
        cy += rng.uniform(-0.05, 0.05) * bh
    half = max(64.0, 0.5 * ctx * max(bw, bh))
    ix1, iy1 = int(round(cx - half)), int(round(cy - half))
    ix2, iy2 = int(round(cx + half)), int(round(cy + half))
    side = max(2, max(ix2 - ix1, iy2 - iy1))
    ix2, iy2 = ix1 + side, iy1 + side

    canvas = np.zeros((side, side), dtype=np.uint8)
    sx1, sy1 = max(0, ix1), max(0, iy1)
    sx2, sy2 = min(w, ix2), min(h, iy2)
    dx1, dy1 = sx1 - ix1, sy1 - iy1
    if sx2 > sx1 and sy2 > sy1:
        canvas[dy1:dy1 + (sy2 - sy1), dx1:dx1 + (sx2 - sx1)] = gray_u8[sy1:sy2, sx1:sx2]

    mask = np.zeros((side, side), dtype=np.uint8)
    shifted = np.round(pts - np.array([[ix1, iy1]], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask, [shifted], 255)

    g_res = cv2.resize(canvas, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    m_res = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

    if augment and rng is not None:
        if rng.random() < 0.5:
            g_res = g_res[:, ::-1].copy(); m_res = m_res[:, ::-1].copy()
        if rng.random() < 0.5:
            g_res = g_res[::-1, :].copy(); m_res = m_res[::-1, :].copy()
        k = rng.randint(0, 3)
        if k:
            g_res = np.rot90(g_res, k).copy(); m_res = np.rot90(m_res, k).copy()
        if rng.random() < 0.6:
            # Mild thermal AGC gain/offset jitter (only on non-black panel pixels)
            nz = g_res > 0
            alpha = rng.uniform(0.85, 1.15)
            beta = rng.uniform(-15.0, 15.0)
            gf = g_res.astype(np.float32) * alpha + beta
            g_res = np.where(nz, np.clip(gf, 1, 255), 0).astype(np.uint8)

    phys = make_physics_3ch(g_res)
    x = np.empty((4, img_size, img_size), dtype=np.float32)
    x[:3] = phys.transpose(2, 0, 1)
    x[3] = m_res.astype(np.float32) / 255.0
    return torch.from_numpy(x)

def load_all_compliant():
    t0 = time.time()
    gray_cache = {}
    pv_tr_pos, pv_tr_neg, pv_val = [], [], []
    off_tr_pos, off_tr_neg, off_val = [], [], []

    # 1. PV-HSD-2025 masked (INFERNO LUT inverted to linear uint8 gray)
    meta = json.loads((PVHSD_DIR / "panels_meta.json").read_text(encoding="utf-8"))
    lut_dir = PVHSD_DIR / "gray_lut"
    lut_dir.mkdir(exist_ok=True)
    for idx, (stem, rec) in enumerate(sorted(meta.items()), 1):
        k = f"pv:{stem}"
        gp = lut_dir / f"{stem}.png"
        if gp.exists():
            gray_cache[k] = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        else:
            im = cv2.imread(str(PVHSD_DIR / "images" / f"{stem}.jpg"))
            g = invert_inferno_bgr_gpu(im)
            cv2.imwrite(str(gp), g)
            gray_cache[k] = g
        for p in rec["panels"]:
            it = {"k": k, "pts": np.asarray(p["pts"], dtype=np.float32), "y": int(p["y"])}
            if rec["split"] == "val":
                pv_val.append(it)
            elif it["y"] == 1:
                pv_tr_pos.append(it)
            else:
                pv_tr_neg.append(it)
        if idx % 1000 == 0:
            print(f"  LUT-inverted PV-HSD {idx}/{len(meta)} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Official train/IR (native uint8 gray; Fold 0 held out)
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(GROUPS_CSV.open(encoding="utf-8"))}
    for lbl_p in sorted((TRAIN_IR / "label").glob("*.json")):
        fid = lbl_p.stem
        g_name = groups[fid]
        im = cv2.imread(str(TRAIN_IR / "image" / f"{fid}.jpg"))
        k = f"off:{fid}"
        gray_cache[k] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        d = json.loads(lbl_p.read_text(encoding="utf-8"))
        for s in d.get("shapes", []):
            lbl = s.get("label")
            if lbl not in ("hotspot", "solar_panel"): continue
            pts = np.asarray(s["points"], dtype=np.float32)
            if len(pts) < 3: continue
            it = {"k": k, "pts": pts, "y": 1 if lbl == "hotspot" else 0}
            if g_name in FOLD0_GROUPS:
                off_val.append(it)
            elif it["y"] == 1:
                off_tr_pos.append(it)
            else:
                off_tr_neg.append(it)

    print(f"Loaded ALL in {time.time()-t0:.1f}s | PV_tr=({len(pv_tr_pos)}+/{len(pv_tr_neg)}-) PV_val={len(pv_val)}({sum(x['y'] for x in pv_val)}+) | OFF_tr=({len(off_tr_pos)}+/{len(off_tr_neg)}-) OFF_val={len(off_val)}({sum(x['y'] for x in off_val)}+)", flush=True)
    return gray_cache, pv_tr_pos, pv_tr_neg, pv_val, off_tr_pos, off_tr_neg, off_val

class CompliantTrainDS(Dataset):
    def __init__(self, gray_cache, pv_pos, pv_neg, off_pos, off_neg, seed=42):
        self.gray_cache = gray_cache
        self.pv_pos = pv_pos; self.pv_neg = pv_neg
        self.off_pos = off_pos; self.off_neg = off_neg
        self.rng = random.Random(seed)
        self.items = []
        self.resample()
    def resample(self):
        # 4000 PV pos + 1000 Off pos (oversampled) + 10000 PV neg + 2500 Off neg = 17,500 / epoch
        p1 = self.rng.sample(self.pv_pos, min(2500, len(self.pv_pos)))
        p2 = [self.rng.choice(self.off_pos) for _ in range(600)]
        n1 = self.rng.sample(self.pv_neg, min(6000, len(self.pv_neg)))
        n2 = self.rng.sample(self.off_neg, min(1500, len(self.off_neg)))
        self.items = p1 + p2 + n1 + n2
        self.rng.shuffle(self.items)
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        it = self.items[idx]
        x = crop_physics_sqpad(self.gray_cache[it["k"]], it["pts"], IMG_SIZE, CTX, augment=True, rng=self.rng)
        return x, torch.tensor(it["y"], dtype=torch.float32)

class ValDS(Dataset):
    def __init__(self, gray_cache, items):
        self.gray_cache = gray_cache; self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        it = self.items[idx]
        return crop_physics_sqpad(self.gray_cache[it["k"]], it["pts"], IMG_SIZE, CTX, augment=False), it["y"]

@torch.no_grad()
def eval_loader(model, loader):
    model.eval()
    ys, ss = [], []
    for bx, by in loader:
        bx = bx.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s = model(bx).squeeze(-1).float()
        ys.append(by.numpy()); ss.append(s.cpu().numpy())
    y = np.concatenate(ys); s = np.concatenate(ss)
    ap = average_precision(y, s)
    f1, p, r, thr = best_f1(y, s)
    return {"ap": ap, "f1": f1, "p": p, "r": r, "thr": thr}, s, y

def train_model(name, model, lr, epochs, gray_cache, pv_pos, pv_neg, off_pos, off_neg, pv_val_loader, off_val_loader, save_path, seed):
    t0 = time.time()
    ds = CompliantTrainDS(gray_cache, pv_pos, pv_neg, off_pos, off_neg, seed=seed)
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)

    best_score, best_pv_s, best_off_s = -1.0, None, None
    for ep in range(1, epochs + 1):
        ds.resample()
        model.train()
        loss_sum, nb = 0.0, 0
        for bx, by in loader:
            bx = bx.cuda(non_blocking=True)
            by_sm = by.cuda(non_blocking=True) * 0.96 + 0.02
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(bx).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, by_sm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            update_ema(ema, model, 0.985)
            loss_sum += float(loss.item()); nb += 1
        sched.step()
        if ep >= 1:
            mpv, spv, ypv = eval_loader(ema, pv_val_loader)
            moff, soff, yoff = eval_loader(ema, off_val_loader)
            combo = 0.5 * mpv["ap"] + 0.5 * moff["ap"]
            print(f"[{name}] ep={ep:02d}/{epochs} loss={loss_sum/nb:.4f} | PV_val AP={mpv['ap']:.4f} F1={mpv['f1']:.4f}(P={mpv['p']:.3f},R={mpv['r']:.3f}) | OFF_F0 AP={moff['ap']:.4f} F1={moff['f1']:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if combo > best_score:
                best_score = combo; best_pv_s = spv; best_off_s = soff
                torch.save({"model": ema.state_dict(), "pv_val": mpv, "off_val": moff}, save_path)
        else:
            print(f"[{name}] ep={ep:02d}/{epochs} loss={loss_sum/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
    print(f"==> [{name}] BEST combo_ap={best_score:.4f} saved to {save_path}", flush=True)
    return best_pv_s, ypv, best_off_s, yoff

def main():
    gray_cache, pv_pos, pv_neg, pv_val, off_pos, off_neg, off_val = load_all_compliant()
    pv_val_loader = DataLoader(ValDS(gray_cache, pv_val), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    off_val_loader = DataLoader(ValDS(gray_cache, off_val), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    m_v2 = build_model("convnextv2_base", in_chans=4)
    pv_v2, ypv, off_v2, yoff = train_model("v6_phys_v2", m_v2, 4e-5, 8, gray_cache, pv_pos, pv_neg, off_pos, off_neg, pv_val_loader, off_val_loader, BEST_DIR / "v6_physics_convnextv2.pt", 42)
    del m_v2; torch.cuda.empty_cache()

    m_d3 = build_dinov3_convnext_4ch()
    pv_d3, ypv, off_d3, yoff = train_model("v6_phys_d3", m_d3, 3e-5, 8, gray_cache, pv_pos, pv_neg, off_pos, off_neg, pv_val_loader, off_val_loader, BEST_DIR / "v6_physics_dinov3.pt", 101)
    del m_d3; torch.cuda.empty_cache()

    print("\n=== COMPLIANT V6 PHYSICS ENSEMBLE RESULTS ===", flush=True)
    for w in [0.0, 0.4, 0.5, 0.6, 1.0]:
        epv = w * pv_v2 + (1 - w) * pv_d3
        eoff = w * off_v2 + (1 - w) * off_d3
        ap_pv = average_precision(ypv, epv); f1_pv, ppv, rpv, tpv = best_f1(ypv, epv)
        ap_off = average_precision(yoff, eoff); f1_off, poff, roff, toff = best_f1(yoff, eoff)
        print(f"  w_v2={w:.1f} -> PV_val(600seq) AP={ap_pv:.4f} F1={f1_pv:.4f}(P={ppv:.3f},R={rpv:.3f},thr={tpv:.2f}) | OFF_F0 AP={ap_off:.4f} F1={f1_off:.4f}(P={poff:.3f},R={roff:.3f},thr={toff:.2f})", flush=True)

if __name__ == "__main__":
    main()
