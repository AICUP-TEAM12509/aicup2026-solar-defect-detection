"""WP47: crack detection as patch-level anomaly against a memory bank of normal modules (PatchCore / AnomalyDINO
style), instead of a classifier trained on ~3 cracked physical modules (WP39 used one pooled embedding per crop).

Crops: runs/wp7/cls/EO-hr-gt-crops.npz (GT module crops 192x320 RGB, texts != "" -> crack, groups).
Features: frozen DINOv2 patch tokens (224x378 input -> 16x27 grid), L2-normalised.
Bank: normal crops from groups != held (sampled), stored per grid position; a query patch is compared with bank
patches at the same position and its 8 neighbours (position constraint). Crop score = top-k mean of patch NN
distances. Eval per held group (all positives + sampled negatives): AP vs CNN OOF and a rank-mean fusion.
usage: python -I scripts/wp47_patch_memory.py --arch vits14
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def patch_feats(model, x, batch=64):
    import numpy as np
    import torch
    import torch.nn.functional as F
    mean = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(x), batch):
            t = torch.from_numpy(x[s:s + batch]).cuda().permute(0, 3, 1, 2).float() / 255
            t = F.interpolate(t, size=(224, 378), mode="bilinear", align_corners=False)
            f = model.forward_features(((t - mean) / std).half())["x_norm_patchtokens"].float()
            out.append(F.normalize(f, dim=-1).half().view(len(t), 16, 27, -1).cpu())
    return torch.cat(out)


def scores(bank, q, topk=10):
    """bank: Nb,16,27,D ; q: Nq,16,27,D -> Nq crop scores (top-k mean of positional NN cosine distance)."""
    import torch
    import torch.nn.functional as F
    Nq = len(q)
    best = torch.full((Nq, 16, 27), 2.0, device="cuda")
    b = bank.cuda()
    pad = F.pad(b.permute(0, 3, 1, 2), (1, 1, 1, 1), value=0).permute(0, 2, 3, 1)  # Nb,18,29,D
    for s in range(0, Nq, 32):
        qq = q[s:s + 32].cuda()
        for dy in range(3):
            for dx in range(3):
                bb = pad[:, dy:dy + 16, dx:dx + 27]  # Nb,16,27,D
                sim = torch.einsum("qyxd,byxd->qyxb", qq.float(), bb.float()).amax(-1)
                best[s:s + 32] = torch.minimum(best[s:s + 32], 1 - sim)
    flat = best.view(Nq, -1)
    return flat.topk(topk, dim=1).values.mean(1).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="vits14")
    p.add_argument("--bank", type=int, default=1500)
    p.add_argument("--neg", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    import numpy as np
    from scipy.stats import rankdata
    from sklearn.metrics import average_precision_score
    from wp39_dino_probe import load_backbone
    z = np.load("D:/aicup-solar/runs/wp7/cls/EO-hr-gt-crops.npz")
    y = (z["texts"] != "").astype(int); g = z["groups"]; X = z["x"]
    oof = np.load("D:/aicup-solar/runs/wp7/cls/EO-hr-oof.npy")
    rng = np.random.default_rng(a.seed)
    model = load_backbone(a.arch)
    res = {}
    for held in ["G04", "G01", "G07"]:
        normal_other = np.nonzero((g != held) & (y == 0))[0]
        bank_idx = rng.choice(normal_other, min(a.bank, len(normal_other)), replace=False)
        neg = np.nonzero((g == held) & (y == 0))[0]
        ev = np.concatenate([np.nonzero((g == held) & (y == 1))[0], rng.choice(neg, min(a.neg, len(neg)), replace=False)])
        bank = patch_feats(model, X[np.sort(bank_idx)])
        s = scores(bank, patch_feats(model, X[ev]))
        yy = y[ev]
        fuse = rankdata(s) + rankdata(oof[ev])
        res[held] = dict(pos=int(yy.sum()), n=int(len(ev)),
                         cnn_oof=round(float(average_precision_score(yy, oof[ev])), 4),
                         patch_memory=round(float(average_precision_score(yy, s)), 4),
                         fused=round(float(average_precision_score(yy, fuse)), 4))
        print(held, res[held], flush=True)
    print(json.dumps(dict(arch=a.arch, bank=a.bank, per_group_AP=res)))


if __name__ == "__main__":
    main()
