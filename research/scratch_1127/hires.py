import sys, json
from pathlib import Path
REPO = Path("C:/Users/李尼克/Desktop/testapp/aicup-solar")
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import average_precision_score
from aicup_solar import module_split as ms, module_cls as mc
from module_split import load_samples
from wp39_dino_probe import load_backbone

ROOT = Path("D:/aicup-solar/runs/wp7")
H, W = int(sys.argv[1]), int(sys.argv[2])  # crop size; model input = (H//14*14, W//14*14)
held = sys.argv[3] if len(sys.argv) > 3 else "G01"
z = np.load(ROOT / "cls/EO-hr-gt-crops.npz")
rows = z["rows"]; y = (z["texts"] != "").astype(int); g = z["groups"]
rng = np.random.default_rng(0)
pos = np.nonzero((g == held) & (y == 1))[0]
neg = rng.choice(np.nonzero((g == held) & (y == 0))[0], 1500, replace=False)
bank = rng.choice(np.nonzero((g != held) & (y == 0))[0], 1000, replace=False)
samples, _ = load_samples(ROOT, "EO")

def crops(ids):
    out = []; cache = {}
    for i in ids:
        si, j, _ = rows[i]
        if si not in cache:
            cache.clear(); cache[si] = mc.classifier_view(ms.read_rgb(samples[si].images["image"].uri), "EO")
        out.append(mc.warp(cache[si], mc.module_quad(samples[si].instances[j].polygon), size=(H, W)))
    return np.stack(out)

model = load_backbone("vits14")
gh, gw = H // 14, W // 14
mean = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1); std = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
def feats(x):
    out = []
    with torch.no_grad():
        for s in range(0, len(x), 16):
            t = torch.from_numpy(x[s:s+16]).cuda().permute(0, 3, 1, 2).float() / 255
            t = F.interpolate(t, size=(gh * 14, gw * 14), mode="bilinear", align_corners=False)
            f = model.forward_features(((t - mean) / std).half())["x_norm_patchtokens"].float()
            out.append(F.normalize(f, dim=-1).half().view(len(t), gh, gw, -1).cpu())
    return torch.cat(out)
def score(b, q, topk=10):
    best = torch.full((len(q), gh, gw), 2.0, device="cuda")
    pad = F.pad(b.cuda().permute(0, 3, 1, 2), (1, 1, 1, 1)).permute(0, 2, 3, 1)
    for s in range(0, len(q), 8):
        qq = q[s:s+8].cuda().float()
        for dy in range(3):
            for dx in range(3):
                sim = torch.einsum("qyxd,byxd->qyxb", qq, pad[:, dy:dy+gh, dx:dx+gw].float()).amax(-1)
                best[s:s+8] = torch.minimum(best[s:s+8], 1 - sim)
    return best.view(len(q), -1).topk(topk, 1).values.mean(1).cpu().numpy()
ev = np.concatenate([pos, neg]); yy = y[ev]
B = feats(crops(np.sort(bank))); Q = feats(crops(ev))
s = score(B, Q)
oof = np.load(ROOT / "cls/EO-hr-oof.npy")[ev]
from scipy.stats import rankdata
print(json.dumps(dict(H=H, W=W, held=held, pos=int(yy.sum()), n=len(ev), patch=round(float(average_precision_score(yy, s)), 4),
      cnn=round(float(average_precision_score(yy, oof)), 4), fused=round(float(average_precision_score(yy, rankdata(s) + rankdata(oof))), 4))))
