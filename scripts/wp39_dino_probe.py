"""WP39: frozen DINOv2 features + linear head for EO crack (few independent crack modules).

Extract features of the cached EO GT module crops (runs/wp7/cls/EO-hr-gt-crops.npz) with a frozen DINOv2 backbone
(local torch hub repo + cached checkpoint, no download), then score leave-one-group-out logistic regression for
crack and compare the per-group AP with the existing CNN OOF (EO-hr-oof.npy). Training labels only.
usage: python -I scripts/wp39_dino_probe.py extract --arch vits14
       python -I scripts/wp39_dino_probe.py probe --arch vits14
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path("D:/aicup-solar/runs")
HUB = Path.home() / ".cache/torch/hub"


def load_backbone(arch):
    import torch
    model = torch.hub.load(str(HUB / "facebookresearch_dinov2_main"), f"dinov2_{arch}", source="local", pretrained=False)
    state = torch.load(HUB / "checkpoints" / f"dinov2_{arch}_pretrain.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.cuda().eval().half()


def features(model, x, batch=128):
    """x: N,H,W,3 uint8 RGB crops -> N, 3*D (cls, mean patch, max patch) features."""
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
            t = ((t - mean) / std).half()
            f = model.forward_features(t)
            cls, pt = f["x_norm_clstoken"], f["x_norm_patchtokens"]
            out.append(torch.cat([cls, pt.mean(1), pt.amax(1)], 1).float().cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["extract", "probe"])
    p.add_argument("--arch", default="vits14")
    p.add_argument("--crops", type=Path, default=ROOT / "wp7/cls/EO-hr-gt-crops.npz")
    p.add_argument("--oof", type=Path, default=ROOT / "wp7/cls/EO-hr-oof.npy")
    p.add_argument("--out", type=Path, default=ROOT / "wp39")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    import numpy as np
    a.out.mkdir(parents=True, exist_ok=True)
    feat_path = a.out / f"EO-{a.arch}-gt-feat.npy"
    z = np.load(a.crops)
    if a.cmd == "extract":
        x = z["x"]  # module_cls stores RGB crops
        f =features(load_backbone(a.arch), x)
        np.save(feat_path, f.astype(np.float16))
        print(json.dumps(dict(out=str(feat_path), shape=f.shape)))
        return
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler
    f = np.load(feat_path).astype(np.float32)
    y = (z["texts"] != "").astype(int)
    g = z["groups"]
    oof = np.load(a.oof)
    res = {}
    for held in ["G04", "G01", "G07"]:
        tr, te = g != held, g == held
        sc = StandardScaler().fit(f[tr])
        for C in [.01, .1]:
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(f[tr]), y[tr])
            s = clf.decision_function(sc.transform(f[te]))
            res.setdefault(held, {})[f"dino_C{C}"] = round(float(average_precision_score(y[te], s)), 4)
        res[held]["cnn_oof"] = round(float(average_precision_score(y[te], oof[te])), 4)
        res[held]["pos"] = int(y[te].sum()); res[held]["n"] = int(te.sum())
    print(json.dumps(dict(arch=a.arch, per_group_AP=res)))


if __name__ == "__main__":
    main()
