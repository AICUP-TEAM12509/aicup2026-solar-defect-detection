import csv, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import cv2, numpy as np, timm, torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/mnt/data/gemma4-hotspot")
from goal_vision_sweep import BEST_DIR, DATA_ROOT
from goal_vision_sweep_r2 import build_model
from train_v6_physics_compliant import invert_inferno_bgr_gpu, crop_physics_sqpad, IMG_SIZE, CTX

TEST_ROOT = DATA_ROOT / "9_30_test_set"
TEST_CSV = DATA_ROOT / "author-kit_1012/test_images.csv"
IR_PANELS = Path("/tmp/goal_work/test_ir_panels_y26.json")
FULL_V5 = Path("/mnt/data/gemma4-hotspot/full_submission_v5.json")
BEST_REASONS = json.loads(Path("/mnt/data/gemma4-hotspot/best_reasons.json").read_text(encoding="utf-8"))
OUT_SCORES = Path("/mnt/data/gemma4-hotspot/test_ir_v6_physics_scores.json")
OUT_V6 = Path("/mnt/data/gemma4-hotspot/full_submission_v6_compliant.json")
HS_REASON = BEST_REASONS["hotspot"]["recommended"]

class TestPhysDS(Dataset):
    def __init__(self, gray_cache, items):
        self.gray_cache = gray_cache; self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        k, pts = self.items[idx]
        return crop_physics_sqpad(self.gray_cache[k], pts, IMG_SIZE, CTX, augment=False), idx

@torch.no_grad()
def main():
    t0 = time.time()
    panels_map = json.loads(IR_PANELS.read_text(encoding="utf-8"))
    gray_cache, frame_p999, is_pal_map = {}, {}, {}
    items, meta = [], []

    for k, polys in panels_map.items():
        if not polys: continue
        im = cv2.imread(str(TEST_ROOT / k))
        diff = int(np.abs(im[:,:,0].astype(int)-im[:,:,1].astype(int)).max() + np.abs(im[:,:,1].astype(int)-im[:,:,2].astype(int)).max())
        is_pal = diff > 3
        is_pal_map[k] = is_pal
        g = invert_inferno_bgr_gpu(im) if is_pal else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        gray_cache[k] = g
        nz = g[g > 3]
        p999 = float(np.percentile(nz, 99.9)) if len(nz) > 0 else 255.0
        frame_p999[k] = p999
        h, w = g.shape[:2]
        for p in polys:
            pts = np.asarray(p, dtype=np.float32)
            # Compute panel max intensity on LUT-inverted linear gray for 98% rule
            x1 = max(0, int(pts[:,0].min())); y1 = max(0, int(pts[:,1].min()))
            x2 = min(w, int(pts[:,0].max()) + 1); y2 = min(h, int(pts[:,1].max()) + 1)
            sub = g[y1:y2, x1:x2]
            m = np.zeros(sub.shape, dtype=np.uint8)
            cv2.fillPoly(m, [np.round(pts - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)], 1)
            vals = sub[m > 0]
            pmax = float(vals.max()) if len(vals) > 0 else 0.0
            pass98 = (pmax >= 0.98 * p999)
            items.append((k, pts))
            meta.append((k, p, is_pal, pass98, round(pmax, 1), round(p999, 1)))

    print(f"Prepared {len(items)} test IR panels (LUT-inverted) in {time.time()-t0:.1f}s", flush=True)

    m_v2 = build_model("convnextv2_base", in_chans=4).eval()
    m_v2.load_state_dict(torch.load(BEST_DIR / "v6_physics_convnextv2.pt", map_location="cpu", weights_only=False)["model"])
    m_d3 = timm.create_model("convnext_base", pretrained=False, in_chans=4, num_classes=1).cuda().eval()
    m_d3.load_state_dict(torch.load(BEST_DIR / "v6_physics_dinov3.pt", map_location="cpu", weights_only=False)["model"])

    loader = DataLoader(TestPhysDS(gray_cache, items), batch_size=64, shuffle=False, num_workers=6, pin_memory=True)
    sv2 = np.zeros(len(items), dtype=np.float32)
    sd3 = np.zeros(len(items), dtype=np.float32)
    for bx, idxs in loader:
        bx = bx.cuda(non_blocking=True)
        n_real = bx.shape[0]
        if n_real < 64:
            bx = torch.cat([bx, torch.zeros((64 - n_real, 4, IMG_SIZE, IMG_SIZE), device="cuda")], dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v = m_v2(bx).squeeze(-1)[:n_real].float()
            d = m_d3(bx).squeeze(-1)[:n_real].float()
        sv2[idxs.numpy()] = v.cpu().numpy()
        sd3[idxs.numpy()] = d.cpu().numpy()

    ens = 0.5 * sv2 + 0.5 * sd3
    print(f"Scored all {len(items)} panels in {time.time()-t0:.1f}s!", flush=True)

    # Save raw scores for pooling / fusion with gdl or threshold sweeps
    by_img = defaultdict(list)
    for (k, p, is_pal, pass98, pmax, p999), v, d, s in zip(meta, sv2.tolist(), sd3.tolist(), ens.tolist()):
        by_img[k].append({"is_pal": is_pal, "pass98": pass98, "pmax": pmax, "p999": p999, "v2": round(v, 4), "d3": round(d, 4), "s": round(s, 4)})
    OUT_SCORES.write_text(json.dumps(by_img), encoding="utf-8")

    # Print sweep: gray vs color (with and without 98% physical rule on color)
    for thr in [0.5, 0.8, 1.0, 1.19, 1.4, 1.6, 1.8]:
        g_cnt = sum(1 for (_, _, is_p, _, _, _), s in zip(meta, ens) if (not is_p) and s >= thr)
        p_all = sum(1 for (_, _, is_p, _, _, _), s in zip(meta, ens) if is_p and s >= thr)
        p_98  = sum(1 for (_, _, is_p, p98, _, _), s in zip(meta, ens) if is_p and p98 and s >= thr)
        print(f"  thr={thr:4.2f} -> GRAY={g_cnt:4d} ({g_cnt/496:.2f}/img) | PAL_raw={p_all:4d} ({p_all/200:.2f}/img) | PAL_98%={p_98:4d} ({p_98/200:.2f}/img) | TOT(gray+pal98)={g_cnt+p_98:4d}", flush=True)

    # Build compliant v6 submission using PV-HSD val-optimal thr=1.19 (with 98% rule on color IR, keeping gray intact for TEXT protection!)
    THR = 1.19
    base_v5 = json.loads(FULL_V5.read_text(encoding="utf-8"))
    out = {}
    cnt = Counter()
    # Keep EO from full_submission_v5, replace IR with compliant v6 physics-prior predictions
    ir_by_k = defaultdict(list)
    for (k, p, is_pal, pass98, _, _), s in zip(meta, ens.tolist()):
        is_hs = (s >= THR) and (pass98 if is_pal else True)
        if is_hs:
            ir_by_k[k].append({"label": "hotspot", "points": p, "reason": HS_REASON})
            cnt["IR:hotspot"] += 1
        else:
            ir_by_k[k].append({"label": "solar_panel", "points": p})
            cnt["IR:solar_panel"] += 1

    with open(TEST_CSV, "r", encoding="utf-8") as f:
        test_keys = [row["filename"] for row in csv.DictReader(f)]
    for k in test_keys:
        if k.startswith("test/IR/"):
            out[k] = ir_by_k.get(k, [])
        else:
            out[k] = base_v5[k]
            for o in out[k]:
                cnt[f"EO:{o['label']}"] += 1

    OUT_V6.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Saved {OUT_V6} (thr={THR} + 98% color gate) | counts={dict(sorted(cnt.items()))}", flush=True)

if __name__ == "__main__":
    main()
