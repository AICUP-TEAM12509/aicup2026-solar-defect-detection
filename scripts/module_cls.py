"""Module crops + anomaly classifier with group CV. Run with python -I.

  crops --modality EO                    GT-module crops for training
  cv    --modality EO                    3-fold group CV, writes OOF probabilities
  fit   --modality EO                    final model on all training data
  cause --modality EO                    root-cause classifier (per-fold + final)
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from aicup_solar import module_split as ms, module_cls as mc
from module_split import load_samples, fold_indices

ANOMALY = {"EO": "crack", "IR": "hotspot"}


def crops(a):
    samples, own = load_samples(a.root, a.modality)
    x, rows, texts = [], [], []
    for n, index in enumerate(own):
        sample = samples[index]
        image = mc.classifier_view(ms.read_rgb(sample.images["image"].uri), a.modality)
        for j, inst in enumerate(sample.instances):
            quad = mc.module_quad(inst.polygon)
            if quad is None:
                continue
            x.append(mc.warp(image, quad, size=tuple(a.size))); rows.append((index, j, int(inst.label != "solar_panel"))); texts.append(inst.text or "")
        if n % 200 == 0:
            print(json.dumps(dict(images=n, crops=len(x))), flush=True)
    out = a.root / "cls"; out.mkdir(exist_ok=True)
    np.savez(out / f"{a.modality}{a.tag}-gt-crops.npz", x=np.stack(x), rows=np.array(rows), texts=np.array(texts), groups=np.array([samples[i].group_id for i, _, _ in rows]))
    print(json.dumps(dict(crops=len(x), anomalies=int(sum(r[2] for r in rows)))))


class Crops(torch.utils.data.Dataset):
    def __init__(self, x, y, palette, length, seed):
        self.x, self.y, self.palette, self.length, self.seed = x, y, palette, length, seed
        self.pos, self.neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    def __len__(self):
        return self.length

    def __getitem__(self, item):
        rng = np.random.default_rng([self.seed, item, int(torch.randint(0, 2**31 - 1, (1,)))])
        pool = self.pos if rng.random() < .3 else self.neg  # anomalies are <2 % of modules
        if not len(pool):
            pool = self.neg if len(self.neg) else self.pos
        if not len(pool):
            raise ValueError("No training crops")
        k = int(pool[rng.integers(len(pool))])
        return torch.from_numpy(mc.augment(self.x[k], rng, self.palette)), torch.tensor(float(self.y[k]))


class CauseCrops(Crops):
    def __init__(self, x, y, palette, length, seed, classes):
        super().__init__(x, y, palette, length, seed)
        self.pools = [np.flatnonzero(y == c) for c in range(classes)]
        self.pools = [p for p in self.pools if len(p)]

    def __getitem__(self, item):
        rng = np.random.default_rng([self.seed, item, int(torch.randint(0, 2**31 - 1, (1,)))])
        pool = self.pools[int(rng.integers(len(self.pools)))]  # class-balanced
        k = int(pool[rng.integers(len(pool))])
        return torch.from_numpy(mc.augment(self.x[k], rng, self.palette)), torch.tensor(float(self.y[k]))


def fit_model(x, y, a, seed, classes=1, dataset=None):
    """classes=1: anomaly vs normal (BCE). classes>1: root cause among anomalies (CE)."""
    torch.manual_seed(seed); torch.backends.cudnn.benchmark = True
    model = mc.ModuleNet(classes=classes, arch=a.arch).cuda()
    steps = a.epochs * a.iters
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, a.lr, total_steps=steps, pct_start=.1)
    scaler = torch.amp.GradScaler()
    palette = 0.  # thermal palettes are removed by classifier_view, not augmented
    if dataset is None:
        dataset = Crops(x, y, palette, a.iters * a.batch, seed) if classes == 1 else CauseCrops(x, y, palette, a.iters * a.batch, seed, classes)
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch, num_workers=a.workers, persistent_workers=a.workers > 0, drop_last=True)
    model.train()
    for epoch in range(a.epochs):
        total = 0.
        for xb, yb in loader:
            xb, yb = xb.cuda(non_blocking=True), yb.cuda(non_blocking=True)
            with torch.autocast("cuda"):
                out = model(xb)
            loss = F.binary_cross_entropy_with_logits(out[:, 0].float(), yb) if classes == 1 else F.cross_entropy(out.float(), yb.long(), label_smoothing=.05)
            optimizer.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); schedule.step()
            total += float(loss.detach())
        print(json.dumps(dict(epoch=epoch, loss=round(total / len(loader), 4))), flush=True)
    return model.eval()


@torch.no_grad()
def predict(model, x, batch=256):
    """Flip-averaged probability: (N,) for the binary model, (N,C) for causes."""
    out = []
    for start in range(0, len(x), batch):
        xb = torch.from_numpy(x[start:start + batch]).cuda().permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda"):
            logits = sum(model(v).float() for v in (xb, xb.flip(-1), xb.flip(-2), xb.flip(-1).flip(-2))) / 4
        out.append((torch.sigmoid(logits[:, 0]) if logits.shape[1] == 1 else torch.softmax(logits, 1)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def cause_labels(a, data):
    from aicup_solar.causes import cause, CAUSES
    names = CAUSES[ANOMALY[a.modality]]
    keep = np.flatnonzero(data["rows"][:, 2] == 1)
    return keep, np.array([names.index(cause(ANOMALY[a.modality], str(t).strip())) for t in data["texts"][keep]]), names


def cause(a):
    """Root-cause classifier among anomalies: per-fold models (for OOF scoring) and a final model."""
    data = np.load(a.root / "cls" / f"{a.modality}{a.tag}-gt-crops.npz"); keep, y, names = cause_labels(a, data)
    x = data["x"][keep]; rows = data["rows"][keep]
    samples, _ = load_samples(a.root, a.modality); report = []
    for fold in range(3):
        train_idx, val_idx = fold_indices(samples, fold)
        tr = np.isin(rows[:, 0], train_idx); va = np.isin(rows[:, 0], val_idx)
        model = fit_model(x[tr], y[tr], a, a.seed + fold, classes=len(names))
        torch.save(model.state_dict(), a.root / "cls" / f"{a.modality}{a.tag}-cause-fold{fold}.pt")
        pred = predict(model, x[va]).argmax(1)
        row = dict(fold=fold, n=int(va.sum()), accuracy=float((pred == y[va]).mean()), train_counts=np.bincount(y[tr], minlength=len(names)).tolist(),
                   confusion=[[int(((y[va] == i) & (pred == j)).sum()) for j in range(len(names))] for i in range(len(names))])
        report.append(row); print(json.dumps(row), flush=True)
    model = fit_model(x, y, a, a.seed, classes=len(names))
    torch.save(model.state_dict(), a.root / "cls" / f"{a.modality}{a.tag}-cause-final.pt")
    (a.root / "cls" / f"{a.modality}{a.tag}-cause-report.json").write_text(json.dumps(dict(names=names, folds=report), indent=1))


def cv(a):
    data = np.load(a.root / "cls" / f"{a.modality}{a.tag}-gt-crops.npz"); x, rows = data["x"], data["rows"]; y = rows[:, 2]
    samples, _ = load_samples(a.root, a.modality)
    oof = np.full(len(x), np.nan, np.float32); report = []
    for fold in range(3):
        train_idx, val_idx = fold_indices(samples, fold)
        tr = np.isin(rows[:, 0], train_idx); va = np.isin(rows[:, 0], val_idx)
        model = fit_model(x[tr], y[tr], a, a.seed + fold)
        oof[va] = predict(model, x[va])
        torch.save(model.state_dict(), a.root / "cls" / f"{a.modality}{a.tag}-fold{fold}.pt")
        row = dict(fold=fold, positives=int(y[va].sum()), ap=float(average_precision_score(y[va], oof[va])), auc=float(roc_auc_score(y[va], oof[va])))
        for t in (.3, .5, .7, .9):
            hit = oof[va] >= t
            row[f"p@{t}"] = round(float((y[va][hit] == 1).mean()) if hit.any() else 0., 4); row[f"r@{t}"] = round(float(hit[y[va] == 1].mean()), 4)
        report.append(row); print(json.dumps(row), flush=True)
    np.save(a.root / "cls" / f"{a.modality}{a.tag}-oof.npy", oof)
    report.append(dict(fold="all", ap=float(average_precision_score(y, oof)), auc=float(roc_auc_score(y, oof))))
    (a.root / "cls" / f"{a.modality}{a.tag}-cv-report.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report[-1]))


def fit(a):
    data = np.load(a.root / "cls" / f"{a.modality}{a.tag}-gt-crops.npz")
    model = fit_model(data["x"], data["rows"][:, 2], a, a.seed)
    torch.save(model.state_dict(), a.root / "cls" / f"{a.modality}{a.tag}-final.pt")


def main():
    p = argparse.ArgumentParser(); p.add_argument("command", choices=["crops", "cv", "fit", "cause"])
    p.add_argument("--modality", choices=["EO", "IR"], required=True); p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--epochs", type=int, default=12); p.add_argument("--iters", type=int, default=300); p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--workers", type=int, default=6); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arch", default="resnet34")
    p.add_argument("--size", type=int, nargs=2, default=list(mc.CROP), help="crop height width"); p.add_argument("--tag", default="", help="suffix for crop and model files")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    {"crops": crops, "cv": cv, "fit": fit, "cause": cause}[a.command](a)


if __name__ == "__main__":
    main()
