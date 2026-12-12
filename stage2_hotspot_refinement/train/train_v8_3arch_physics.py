import copy, csv, json, os, random, sys, time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TORCH_HOME", "/tmp/goal_work/torch_cache")

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/mnt/data/gemma4-hotspot")
from goal_vision_sweep import BEST_DIR, DATA_ROOT, average_precision, best_f1
from goal_vision_sweep_r2 import build_model, update_ema
from goal_semisup_dinov3_convnext import build_dinov3_convnext_4ch
from train_v6_physics_compliant import (
    load_all_compliant, CompliantTrainDS, ValDS, eval_loader,
    invert_inferno_bgr_gpu, crop_physics_sqpad, IMG_SIZE, CTX
)

TEST_ROOT = DATA_ROOT / "9_30_test_set"
IR_PANELS = Path("/tmp/goal_work/test_ir_panels_y26.json")
OUT_SCORES = Path("/mnt/data/gemma4-hotspot/test_ir_v8_3arch_scores.json")

def build_transformer_4ch():
    # CAFormer-B36 (MetaFormer with Self-Attention in stages 3-4) works natively at 320x320 with in_chans=4!
    for name in ["caformer_b36.sail_in22k_ft_in1k_384", "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"]:
        try:
            m = timm.create_model(name, pretrained=True, in_chans=4, num_classes=1).cuda()
            print(f"Loaded 3rd architecture: {name}", flush=True)
            return name, m
        except Exception as e:
            print(f"Skip {name}: {e}", flush=True)
    raise RuntimeError("No 3rd transformer model available")

def train_pv_best(name, model, lr, epochs, gray_cache, pv_pos, pv_neg, off_pos, off_neg, pv_val_loader, off_val_loader, save_path, seed):
    t0 = time.time()
    ds = CompliantTrainDS(gray_cache, pv_pos, pv_neg, off_pos, off_neg, seed=seed)
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)

    best_pv_ap, best_pv_s, best_off_s = -1.0, None, None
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
        mpv, spv, ypv = eval_loader(ema, pv_val_loader)
        moff, soff, yoff = eval_loader(ema, off_val_loader)
        print(f"[{name}] ep={ep:02d}/{epochs} loss={loss_sum/nb:.4f} | PV_val AP={mpv['ap']:.4f} F1={mpv['f1']:.4f}(P={mpv['p']:.3f},R={mpv['r']:.3f}) | OFF_F0 AP={moff['ap']:.4f} F1={moff['f1']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        # Save strictly by PV_val AP (600 unseen sequences = true cross-plant benchmark!)
        if mpv["ap"] > best_pv_ap:
            best_pv_ap = mpv["ap"]; best_pv_s = spv; best_off_s = soff
            torch.save({"model": ema.state_dict(), "pv_val": mpv, "off_val": moff}, save_path)
    print(f"==> [{name}] BEST PV_val AP={best_pv_ap:.4f} saved to {save_path}", flush=True)
    return best_pv_s, ypv, best_off_s, yoff

class TestPhysDS(Dataset):
    def __init__(self, gray_cache, items):
        self.gray_cache = gray_cache; self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        k, pts = self.items[idx]
        return crop_physics_sqpad(self.gray_cache[k], pts, IMG_SIZE, CTX, augment=False), idx

@torch.no_grad()
def score_test_3arch(t_arch_name):
    t0 = time.time()
    panels_map = json.loads(IR_PANELS.read_text(encoding="utf-8"))
    gray_cache, items, meta = {}, [], []
    for k, polys in panels_map.items():
        if not polys: continue
        im = cv2.imread(str(TEST_ROOT / k))
        diff = int(np.abs(im[:,:,0].astype(int)-im[:,:,1].astype(int)).max() + np.abs(im[:,:,1].astype(int)-im[:,:,2].astype(int)).max())
        is_pal = diff > 3
        g = invert_inferno_bgr_gpu(im) if is_pal else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        gray_cache[k] = g
        for p in polys:
            items.append((k, np.asarray(p, dtype=np.float32)))
            meta.append((k, is_pal))

    m_v2 = build_model("convnextv2_base", in_chans=4).eval()
    m_v2.load_state_dict(torch.load(BEST_DIR / "v8_phys_convnextv2.pt", map_location="cpu", weights_only=False)["model"])
    m_d3 = timm.create_model("convnext_base", pretrained=False, in_chans=4, num_classes=1).cuda().eval()
    m_d3.load_state_dict(torch.load(BEST_DIR / "v8_phys_dinov3.pt", map_location="cpu", weights_only=False)["model"])
    m_t3 = timm.create_model(t_arch_name, pretrained=False, in_chans=4, num_classes=1).cuda().eval()
    m_t3.load_state_dict(torch.load(BEST_DIR / "v8_phys_transformer.pt", map_location="cpu", weights_only=False)["model"])

    loader = DataLoader(TestPhysDS(gray_cache, items), batch_size=64, shuffle=False, num_workers=6, pin_memory=True)
    sv2 = np.zeros(len(items), dtype=np.float32)
    sd3 = np.zeros(len(items), dtype=np.float32)
    st3 = np.zeros(len(items), dtype=np.float32)
    for bx, idxs in loader:
        bx = bx.cuda(non_blocking=True)
        n_real = bx.shape[0]
        if n_real < 64:
            bx = torch.cat([bx, torch.zeros((64 - n_real, 4, IMG_SIZE, IMG_SIZE), device="cuda")], dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v = m_v2(bx).squeeze(-1)[:n_real].float()
            d = m_d3(bx).squeeze(-1)[:n_real].float()
            t = m_t3(bx).squeeze(-1)[:n_real].float()
        sv2[idxs.numpy()] = v.cpu().numpy()
        sd3[idxs.numpy()] = d.cpu().numpy()
        st3[idxs.numpy()] = t.cpu().numpy()

    ens = (sv2 + sd3 + st3) / 3.0
    by_img = defaultdict(list)
    for (k, is_pal), v, d, t, s in zip(meta, sv2.tolist(), sd3.tolist(), st3.tolist(), ens.tolist()):
        by_img[k].append({"is_pal": is_pal, "v2": round(v, 4), "d3": round(d, 4), "t3": round(t, 4), "s": round(s, 4)})
    OUT_SCORES.write_text(json.dumps(by_img), encoding="utf-8")
    print(f"Saved 3-arch test scores to {OUT_SCORES} ({len(items)} panels in {time.time()-t0:.1f}s)", flush=True)

def main():
    gray_cache, pv_pos, pv_neg, pv_val, off_pos, off_neg, off_val = load_all_compliant()
    pv_val_loader = DataLoader(ValDS(gray_cache, pv_val), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    off_val_loader = DataLoader(ValDS(gray_cache, off_val), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    m_v2 = build_model("convnextv2_base", in_chans=4).eval()
    m_v2.load_state_dict(torch.load(BEST_DIR / "v8_phys_convnextv2.pt", map_location="cpu", weights_only=False)["model"])
    mpv_v2, pv_v2, ypv = eval_loader(m_v2, pv_val_loader)
    moff_v2, off_v2, yoff = eval_loader(m_v2, off_val_loader)
    print(f"[v8_v2 LOADED] PV_val AP={mpv_v2['ap']:.4f} F1={mpv_v2['f1']:.4f} | OFF_F0 AP={moff_v2['ap']:.4f} F1={moff_v2['f1']:.4f}", flush=True)
    del m_v2; torch.cuda.empty_cache()

    m_d3 = build_dinov3_convnext_4ch()
    pv_d3, ypv, off_d3, yoff = train_pv_best("v8_d3", m_d3, 3e-5, 9, gray_cache, pv_pos, pv_neg, off_pos, off_neg, pv_val_loader, off_val_loader, BEST_DIR / "v8_phys_dinov3.pt", 101)
    del m_d3; torch.cuda.empty_cache()

    t_arch_name, m_t3 = build_transformer_4ch()
    pv_t3, ypv, off_t3, yoff = train_pv_best("v8_t3", m_t3, 4e-5, 9, gray_cache, pv_pos, pv_neg, off_pos, off_neg, pv_val_loader, off_val_loader, BEST_DIR / "v8_phys_transformer.pt", 202)
    del m_t3; torch.cuda.empty_cache()

    ens_pv = (pv_v2 + pv_d3 + pv_t3) / 3.0
    ens_off = (off_v2 + off_d3 + off_t3) / 3.0
    ap_pv = average_precision(ypv, ens_pv); f1_pv, ppv, rpv, tpv = best_f1(ypv, ens_pv)
    ap_off = average_precision(yoff, ens_off); f1_off, poff, roff, toff = best_f1(yoff, ens_off)
    print(f"\n=== V8 3-ARCH ENSEMBLE (V2 + DINOv3 + {t_arch_name}) ===", flush=True)
    print(f"  PV_val(600seq): AP={ap_pv:.4f} F1={f1_pv:.4f} (P={ppv:.3f}, R={rpv:.3f}, thr={tpv:.2f})", flush=True)
    print(f"  OFF_F0        : AP={ap_off:.4f} F1={f1_off:.4f} (P={poff:.3f}, R={roff:.3f}, thr={toff:.2f})", flush=True)

    # Calibration check on PV_val negative tail!
    for lo, hi in [(-99, -3.5), (-3.5, -3.0), (-3.0, -2.5), (-2.5, -2.0), (-2.0, -1.0)]:
        mask = (ens_pv > lo) & (ens_pv <= hi)
        n = int(mask.sum()); pos = int(ypv[mask].sum())
        print(f"  PV_val tail ({lo:+.1f}, {hi:+.1f}]: n={n:5d}, pos={pos:4d} (true_pos_rate={pos/max(1,n)*100:.2f}%)", flush=True)

    del gray_cache, pv_val_loader, off_val_loader; torch.cuda.empty_cache()
    score_test_3arch(t_arch_name)

if __name__ == "__main__":
    main()
