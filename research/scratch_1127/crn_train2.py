"""Train the corner refiner with group 3-fold CV; report matched IoU before/after on held-out folds.
usage: crn_train.py EO|IR [epochs] [--final]   (--final trains on all groups and saves crn_{mod}.pt)"""
import sys, json, time
import numpy as np, torch, cv2
from torch import nn
import torchvision
from shapely.geometry import Polygon
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from crn_data import CAN, S
mod = sys.argv[1]; EP = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 12; FINAL = "--final" in sys.argv; TAG = next((a[6:] for a in sys.argv if a.startswith("--tag=")), "")
z = np.load(f"crn_{mod}.npz"); X, Y, P, G, grp = z["X"], z["Y"], z["P"], z["G"], z["grp"]
dev = "cuda"
HF = [1, 0, 3, 2]; VF = [3, 2, 1, 0]  # corner permutation under horizontal / vertical flip (TL,TR,BR,BL)


def net():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.maxpool = nn.Identity(); m.fc = nn.Linear(512, 8); nn.init.zeros_(m.fc.weight); nn.init.zeros_(m.fc.bias)
    return m


def batches(idx, bs, train):
    idx = np.random.permutation(idx) if train else idx
    for a in range(0, len(idx), bs):
        b = idx[a:a + bs]; x = torch.from_numpy(X[b]).to(dev).permute(0, 3, 1, 2).float() / 255; y = torch.from_numpy(Y[b]).to(dev).view(-1, 4, 2)
        if train:
            f = torch.rand(len(b), device=dev) < .5
            x[f] = x[f].flip(-1); yy = y[f][:, HF]; yy[..., 0] = -yy[..., 0]; y[f] = yy
            f = torch.rand(len(b), device=dev) < .5
            x[f] = x[f].flip(-2); yy = y[f][:, VF]; yy[..., 1] = -yy[..., 1]; y[f] = yy
        yield b, (x - .45) / .25, y.reshape(-1, 8)


def fit(tr, ep):
    m = net().to(dev).to(memory_format=torch.channels_last) if False else net().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); steps = ep * ((len(tr) + 255) // 256)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.15)
    sc = torch.amp.GradScaler()
    for e in range(ep):
        m.train(); tl = 0; n = 0
        for b, x, y in batches(tr, 256, True):
            with torch.autocast("cuda"):
                loss = nn.functional.smooth_l1_loss(m(x).float(), y, beta=.5)
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step()
            tl += float(loss) * len(b); n += len(b)
        print(f"  ep {e} loss {tl / n:.4f}", flush=True)
    return m


@torch.no_grad()
def predict(m, idx):
    m.eval(); out = np.zeros((len(idx), 8), np.float32); k = 0
    for b, x, _ in batches(idx, 1024, False):
        with torch.autocast("cuda"):
            p = m(x).float()
            # flip TTA
            ph = m(x.flip(-1)).float().view(-1, 4, 2)[:, HF]; ph[..., 0] = -ph[..., 0]
            pv = m(x.flip(-2)).float().view(-1, 4, 2)[:, VF]; pv[..., 1] = -pv[..., 1]
        out[k:k + len(b)] = ((p.view(-1, 4, 2) + ph + pv) / 3).reshape(-1, 8).cpu().numpy(); k += len(b)
    return out


def to_image(i, off, alpha=1.):
    H = cv2.getPerspectiveTransform(P[i].astype(np.float32), CAN.astype(np.float32))
    c = (CAN + alpha * off.reshape(4, 2)).astype(np.float64)
    return cv2.perspectiveTransform(c[None], np.linalg.inv(H))[0]


def iou(a, b):
    a, b = Polygon(a), Polygon(b)
    if not a.is_valid or not b.is_valid: return 0.
    return a.intersection(b).area / a.union(b).area


if FINAL:
    m = fit(np.arange(len(X)), EP); torch.save(m.state_dict(), f"crn_{mod}{TAG}.pt"); print("saved"); sys.exit()
gs = sorted(set(grp)); fold = {g: k % 3 for k, g in enumerate(gs)}; fid = np.array([fold[g] for g in grp])
pred = np.zeros_like(Y)
for f in range(3):
    t0 = time.time(); tr, te = np.flatnonzero(fid != f), np.flatnonzero(fid == f)
    print(f"fold {f}: train {len(tr)} test {len(te)} groups {[g for g in gs if fold[g] == f]}", flush=True)
    m = fit(tr, EP); pred[te] = predict(m, te); print(f"  {time.time() - t0:.0f}s", flush=True)
np.save(f"crn_{mod}_oofpred{TAG}.npy", pred)
sub = np.random.default_rng(0).choice(len(X), min(12000, len(X)), replace=False)
base = np.array([iou(P[i], G[i]) for i in sub])
for alpha in (.5, .75, 1.):
    ref = np.array([iou(to_image(i, pred[i], alpha), G[i]) for i in sub])
    print(f"{mod} alpha {alpha}: matched IoU {base.mean():.4f} -> {ref.mean():.4f} | worse in {np.mean(ref < base - 1e-6):.2f} | by group",
          {g: round(float(ref[grp[sub] == g].mean() - base[grp[sub] == g].mean()), 4) for g in gs})
