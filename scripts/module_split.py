"""Train / predict / evaluate the module splitter. Run with python -I.

  train   --modality EO --fold 2        (fold -1 = all training data)
  oof     --modality EO --fold 2        write + score validation predictions
Outputs stay on the data disk (confidential images/labels never enter git).
"""
import argparse, json, sys, time
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cv2, numpy as np, torch, yaml
import torch.nn.functional as F
from shapely.geometry import Polygon
from aicup_solar.schema import samples_from_json, samples_to_json, Instance
from aicup_solar.official_split import group_folds
from aicup_solar.official_scoring import evaluate
from aicup_solar import module_split as ms

REPO = Path(__file__).resolve().parents[1]


def load_samples(root, modality, name="train"):
    samples = samples_from_json((root / f"prepared/{name}.json").read_text(encoding="utf-8"))
    return samples, [i for i, s in enumerate(samples) if s.metadata["modality"] == modality]


def fold_indices(samples, fold):
    if fold not in (-1, 0, 1, 2):
        raise ValueError("fold must be -1 (all training) or 0, 1, 2")
    split = yaml.safe_load((REPO / "configs/official_split.yaml").read_text())
    folds = group_folds(samples, split["folds"])
    if fold < 0:
        return list(range(len(samples))), []
    return list(folds[fold].train_indices), list(folds[fold].val_indices)


class Crops(torch.utils.data.Dataset):
    def __init__(self, samples, modality, size, length, seed, scale=None, shrink=ms.SHRINK):
        self.samples, self.modality, self.size, self.length, self.seed = samples, modality, size, length, seed
        self.scale = ms.SCALE[modality] if scale is None else scale
        self.shrink = shrink

    def __len__(self):
        return self.length

    def __getitem__(self, item):
        rng = np.random.default_rng([self.seed, item, int(torch.randint(0, 2**31 - 1, (1,)))])
        sample = self.samples[int(rng.integers(len(self.samples)))]
        scale = self.scale * float(rng.uniform(.8, 1.25))
        rgb = ms.read_rgb(sample.images["image"].uri)
        image = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        interior, union = ms.targets([i.polygon for i in sample.instances], image.shape[:2], scale, shrink=self.shrink)
        size = self.size
        h, w = image.shape[:2]
        # centre crops on a random module so dense regions are well covered
        target = sample.instances[int(rng.integers(len(sample.instances)))].polygon.centroid
        cx = int(target.x * scale + rng.integers(-size // 3, size // 3 + 1)); cy = int(target.y * scale + rng.integers(-size // 3, size // 3 + 1))
        x0 = int(np.clip(cx - size // 2, 0, max(0, w - size))); y0 = int(np.clip(cy - size // 2, 0, max(0, h - size)))
        image, interior, union = (a[y0:y0 + size, x0:x0 + size] for a in (image, interior, union))
        ph, pw = size - image.shape[0], size - image.shape[1]
        if ph or pw:
            image = np.pad(image, ((0, ph), (0, pw), (0, 0))); interior = np.pad(interior, ((0, ph), (0, pw))); union = np.pad(union, ((0, ph), (0, pw)))
        if rng.random() < .5:
            image, interior, union = image[:, ::-1], interior[:, ::-1], union[:, ::-1]
        if rng.random() < .5:
            image, interior, union = image[::-1], interior[::-1], union[::-1]
        if rng.random() < .5:
            image, interior, union = (np.swapaxes(a, 0, 1) for a in (image, interior, union))
        image = np.ascontiguousarray(image)
        foreground = image.max(2, keepdims=True) > 10
        # appearance: palette / grayscale / gain / gamma, never touching the black mask
        choice = rng.random()
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if choice < .30:
            if rng.random() < .5:
                gray = 255 - gray
            image = cv2.cvtColor(cv2.applyColorMap(gray, ms.COLORMAPS[int(rng.integers(len(ms.COLORMAPS)))]), cv2.COLOR_BGR2RGB)
        elif choice < .45:
            image = np.repeat(gray[..., None], 3, 2)
        value = image.astype(np.float32) / 255
        value = np.clip(value ** float(rng.uniform(.6, 1.6)) * float(rng.uniform(.6, 1.4)) + float(rng.uniform(-.1, .1)), 0, 1)
        if rng.random() < .3:
            value = value[..., rng.permutation(3)]
        if rng.random() < .3:
            k = int(rng.choice([3, 5])); value = cv2.GaussianBlur(value, (k, k), 0)
        if rng.random() < .3:  # JPEG artefacts
            q = int(rng.integers(35, 90)); ok, enc = cv2.imencode(".jpg", (value * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
            value = cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32) / 255
        value = value * foreground
        return torch.from_numpy(np.ascontiguousarray(value)).permute(2, 0, 1), torch.from_numpy(np.stack([interior, union]).astype(np.float32))


def loss_fn(logits, target, border_weight=6.):
    # pixels between a module's shrunken interior and its outline decide whether
    # neighbours separate, so they carry extra weight on the interior channel
    weight = torch.ones_like(target)
    weight[:, 0] += border_weight * (target[:, 1] - target[:, 0]).clamp(min=0)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).sum() / weight.sum()
    p = torch.sigmoid(logits)
    inter = (p * target).sum((2, 3)); dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + target.sum((2, 3)) + 1)
    return bce + dice.mean()


def checkpoint(root, modality, fold, tag=""):
    return root / "split" / f"{modality}{tag}-fold{fold}.pt"


def train(a):
    path = checkpoint(a.root, a.modality, a.fold, a.tag)
    if path.exists():
        raise FileExistsError(f"Use a new tag; refusing to overwrite {path}")
    torch.backends.cudnn.benchmark = True
    samples, own = load_samples(a.root, a.modality)
    train_idx, _ = fold_indices(samples, a.fold)
    chosen = [samples[i] for i in train_idx if i in set(own)]
    torch.manual_seed(a.seed)
    model = ms.SplitNet().cuda()
    steps = a.epochs * a.iters
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, a.lr, total_steps=steps, pct_start=.05)
    scaler = torch.amp.GradScaler()
    loader = torch.utils.data.DataLoader(Crops(chosen, a.modality, a.size, a.iters * a.batch, a.seed, a.scale, a.shrink), batch_size=a.batch, num_workers=a.workers,
                                         persistent_workers=a.workers > 0, drop_last=True, pin_memory=True)
    start = time.perf_counter(); model.train()
    for epoch in range(a.epochs):
        total = 0.
        for x, y in loader:
            x = x.cuda(non_blocking=True); y = y.cuda(non_blocking=True)
            with torch.autocast("cuda"):
                out = model(x)
            loss = loss_fn(out.float(), y)
            optimizer.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); schedule.step()
            total += float(loss.detach())
        print(json.dumps(dict(epoch=epoch, loss=round(total / len(loader), 4), minutes=round((time.perf_counter() - start) / 60, 1))), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    from aicup_solar.provenance import file_sha
    torch.save(dict(model=model.state_dict(), args={k: str(v) for k, v in vars(a).items()}, images=len(chosen),
                    training_groups=sorted({s.group_id for s in chosen}),
                    split_sha256=file_sha(REPO / "configs/official_split.yaml"),
                    manifest_sha256=file_sha(a.root / "prepared/train.json")), path)
    print(json.dumps(dict(saved=str(path), images=len(chosen))))


def agnostic(sample):
    return replace(sample, instances=[replace(i, label="solar_panel") for i in sample.instances])


def oof(a):
    samples, own = load_samples(a.root, a.modality)
    _, val_idx = fold_indices(samples, a.fold)
    chosen = [samples[i] for i in val_idx if i in set(own)]
    if a.limit:
        chosen = chosen[::max(1, len(chosen) // a.limit)]
    model = ms.SplitNet(pretrained=False).cuda().eval()
    state = torch.load(checkpoint(a.root, a.modality, a.fold, a.tag), weights_only=True)
    recorded_scale = float(state.get("args", {}).get("scale", ms.SCALE[a.modality]))
    if recorded_scale != a.scale:
        raise ValueError(f"Checkpoint scale {recorded_scale} != requested {a.scale}")
    recorded_shrink = float(state.get("args", {}).get("shrink", ms.SHRINK))
    if recorded_shrink != a.shrink:
        raise ValueError(f"Checkpoint shrink {recorded_shrink} != requested {a.shrink}")
    model.load_state_dict(state["model"])
    cache = []
    start = time.perf_counter()
    for sample in chosen:
        image = ms.working_image(ms.read_rgb(sample.images["image"].uri), a.modality, a.scale)
        # Seed thresholds/topology must use the same probabilities as pipeline.py.
        # A float16 cache can round a below-threshold island into a new module.
        cache.append((image, ms.predict_interior(model, image)))
    print(json.dumps(dict(predicted=len(chosen), seconds=round(time.perf_counter() - start, 1))), flush=True)
    truth = [agnostic(s) for s in chosen]
    grid = [dict(grow=g, fg_threshold=t, max_distance=d, seed_threshold=st, mode=a.mode, refine=not a.no_refine,
                 min_seed=seed, min_area=area, scale=a.scale, shrink=a.shrink)
            for st in a.seed_t for g in a.grow for t in a.fg for d in a.dist for seed in a.min_seed for area in a.min_area]
    if a.one_at_a_time:
        baseline = grid[0]
        grid = [p for p in grid if sum(p[k] != baseline[k] for k in p) <= 1]
    rows = []
    for params in grid:
        pred = []
        for sample, (image, prob) in zip(chosen, cache):
            quads = ms.split_modules(image, prob.astype(np.float32), a.modality, **params)
            pred.append(replace(sample, instances=[Instance(Polygon(q), "solar_panel", confidence=s) for q, s in quads]))
        c = evaluate(truth, pred)["per_class"]["solar_panel"]
        from aicup_solar.official_scoring import class_image
        small_ious = []
        for actual, predicted in zip(truth, pred):
            small = [inst for inst in actual.instances if inst.polygon.area < 300]
            if small:
                ious = class_image(small, predicted.instances)["iou"]
                best_iou = ious.max(axis=1) if ious.shape[1] else np.zeros(len(small))
                small_ious.extend(map(float, best_iou))
        row = dict(**params, f1=c["f1"], recall=c["recall"], precision=c["precision"], gt=c["gt"], pred=c["pred"],
                   small_gt=len(small_ious), small_recall_iou50=float(np.mean(np.array(small_ious) >= .5)) if small_ious else None,
                   small_mean_best_iou=float(np.mean(small_ious)) if small_ious else None)
        rows.append(row); print(json.dumps(row), flush=True)
        if row["f1"] >= max(r["f1"] for r in rows):
            best = pred
    output_tag = a.tag if a.output_tag is None else a.output_tag
    out = a.root / "split" / f"{a.modality}{output_tag}-fold{a.fold}-oof.json"
    out.write_text(samples_to_json(best), encoding="utf-8")
    (a.root / "split" / f"{a.modality}{output_tag}-fold{a.fold}-oof-report.json").write_text(json.dumps(rows, indent=1))


def main():
    p = argparse.ArgumentParser(); p.add_argument("command", choices=["train", "oof"])
    p.add_argument("--modality", choices=["EO", "IR"], required=True); p.add_argument("--fold", type=int, required=True)
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--iters", type=int, default=250); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--tag", default="", help="New suffix; existing checkpoints are never overwritten")
    p.add_argument("--output-tag", help="Separate report tag when evaluating existing weights")
    p.add_argument("--scale", type=float); p.add_argument("--shrink", type=float)
    p.add_argument("--min-seed", type=int, nargs="+", default=[6]); p.add_argument("--min-area", type=int, nargs="+", default=[24])
    p.add_argument("--one-at-a-time", action="store_true", help="Vary each parameter from the first combination independently")
    p.add_argument("--size", type=int, default=512); p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-refine", dest="no_refine", action="store_true"); p.add_argument("--mode", default="assign", choices=["assign", "expand"]); p.add_argument("--seed-t", dest="seed_t", type=float, nargs="+", default=[.5]); p.add_argument("--grow", type=float, nargs="+", default=[0.]); p.add_argument("--fg", type=int, nargs="+", default=[10]); p.add_argument("--dist", type=float, nargs="+", default=[6.])
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    import re
    if not all(re.fullmatch(r"[A-Za-z0-9_-]*", tag) for tag in (a.tag, a.output_tag or "")):
        p.error("tag must contain only letters, digits, '_' or '-'")
    a.scale = ms.SCALE[a.modality] if a.scale is None else a.scale
    a.shrink = ms.SHRINK * a.scale / ms.SCALE[a.modality] if a.shrink is None else a.shrink
    if not np.isfinite(a.scale) or not np.isfinite(a.shrink) or a.scale <= 0 or a.shrink < 0:
        p.error("scale must be positive and shrink nonnegative")
    {"train": train, "oof": oof}[a.command](a)


if __name__ == "__main__":
    main()
