"""WP16: IR anomaly classifier trained with the external InfraredSolarModules data (MIT).

Same protocol as WP14 stage 1 (fixed three group folds, inner single-fold models for
threshold selection, OOF geometry, official soft-IoU hotspot F1 on gray + three
recoloured palettes). The control is the WP14 baseline, whose saved predictions are
reused unchanged. The only difference of variant `ext` is that a share of every batch
comes from external module crops (hotspot-like classes positive, No-Anomaly negative).

Pre-declared gate (one seed): the ext CNN alone must beat the baseline CNN alone on the
recolour mean by >= .05, and ext merged with blob8 must not fall more than .005 below the
best WP14 merged control (.6755). Use python -I; private artifacts stay on D:.
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
import wp14_relative_cnn as w
from aicup_solar import module_cls as mc

POSITIVE = {"Cell", "Cell-Multi", "Hot-Spot", "Hot-Spot-Multi", "Diode", "Diode-Multi", "Cracking"}
NEGATIVE = {"No-Anomaly"}  # shadowing, vegetation, soiling, offline-module: excluded (ambiguous)
EXT_SHARE = .5
EPOCHS, ITERS, BATCH, LR = 12, 300, 64, 5e-4
BUDGET_SECONDS = 2 * 3600


def ext_crop(gray):
    """40x24 portrait module -> 96x160x3 crop laid out like mc.warp (module centred, 25% context)."""
    g = np.ascontiguousarray(np.rot90(gray))  # 24x40, long side horizontal
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    cdf = (np.cumsum(hist) - hist / 2) / hist.sum()
    g = np.clip(np.rint(16 + 239 * cdf[g]), 16, 255).astype(np.uint8)
    h, wd = mc.CROP
    ih, iw = round(h / (1 + 2 * mc.MARGIN)), round(wd / (1 + 2 * mc.MARGIN))
    inner = cv2.resize(g, (iw, ih), interpolation=cv2.INTER_LINEAR)
    top, left = (h - ih) // 2, (wd - iw) // 2
    crop = cv2.copyMakeBorder(inner, top, h - ih - top, left, wd - iw - left, cv2.BORDER_REFLECT)
    return np.repeat(crop[..., None], 3, 2)


def build_ext(root, out):
    bank = out / "ext-x.npy"
    meta = json.loads((root / "module_metadata.json").read_text())
    rows = sorted((int(k), v["image_filepath"], v["anomaly_class"]) for k, v in meta.items() if v["anomaly_class"] in POSITIVE | NEGATIVE)
    y = np.array([c in POSITIVE for _, _, c in rows], np.float32)
    if not bank.exists():
        x = np.stack([ext_crop(cv2.imread(str(root / p), cv2.IMREAD_GRAYSCALE)) for _, p, _ in rows])
        np.save(bank, x)
    np.save(out / "ext-y.npy", y)
    return np.load(bank, mmap_mode="r"), y


class ExtDataset(torch.utils.data.Dataset):
    def __init__(self, wp14_out, ext_path, ext_y, indices, labels, seed, epoch):
        # Paths only: a memmap would be pickled as a full copy into every spawned worker.
        self.wp14_out = wp14_out; self.ext_path = ext_path; self.indices = indices; self.seed = seed; self.epoch = epoch
        self.pools = [indices[labels == 0], indices[labels == 1]]
        self.ext_pools = [np.flatnonzero(ext_y == 0), np.flatnonzero(ext_y == 1)]
        self.x = None; self.ext_x = None

    def __len__(self):
        return ITERS * BATCH

    def __getitem__(self, item):
        cv2.setNumThreads(1)
        if self.x is None:
            self.x = np.load(self.wp14_out / "banks" / "gt-gray" / "x.npy", mmap_mode="r")
            self.ext_x = np.load(self.ext_path, mmap_mode="r")
        rng = np.random.default_rng([self.seed, self.epoch.value, item])
        positive = int(rng.random() < .3)
        if rng.random() < EXT_SHARE:
            pool = self.ext_pools[positive]; crop = self.ext_x[int(pool[int(rng.integers(len(pool)))])]
        else:
            pool = self.pools[positive] if len(self.pools[positive]) else self.pools[0]
            crop = self.x[int(pool[int(rng.integers(len(pool)))])]
        return torch.from_numpy(mc.augment(np.asarray(crop), rng, 0)), torch.tensor(float(positive))


def train(a, ext_x, ext_y, train_groups, seed, groups, labels, eval_groups, case):
    import multiprocessing as mp
    name = f"wp16-ext-{case}-s{seed}"; path = a.out / "models" / (name + ".npz"); path.parent.mkdir(exist_ok=True)
    if path.exists():
        return dict(np.load(path))
    budget_path = a.out / "gpu-budget.json"
    budget = json.loads(budget_path.read_text()) if budget_path.exists() else dict(seconds=0, runs=[])
    if budget["seconds"] + 600 > BUDGET_SECONDS:
        raise RuntimeError("WP16 GPU budget exhausted")
    w.gpu_idle()
    indices = np.flatnonzero(np.isin(groups, train_groups))
    torch.manual_seed(seed); np.random.seed(seed); torch.backends.cudnn.benchmark = True
    model = mc.ModuleNet().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * ITERS, pct_start=.1)
    scaler = torch.amp.GradScaler(); epoch = mp.Value("i", 0)
    loader = torch.utils.data.DataLoader(ExtDataset(a.wp14, a.out / "ext-x.npy", ext_y, indices, labels[indices], seed, epoch),
                                         batch_size=BATCH, num_workers=4, persistent_workers=True, drop_last=True)
    start = time.perf_counter()
    try:
        model.train()
        for e in range(EPOCHS):
            epoch.value = e; total = 0.
            for xb, yb in loader:
                xb = xb.cuda(non_blocking=True); yb = yb.cuda(non_blocking=True)
                with torch.autocast("cuda"):
                    logits = model(xb)
                loss = F.binary_cross_entropy_with_logits(logits[:, 0].float(), yb)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); total += float(loss)
            print(json.dumps(dict(model=name, epoch=e, loss=total / ITERS, s=round(time.perf_counter() - start))), flush=True)
        model.eval(); del loader
        values = w.predict(model, SimpleNamespace(out=a.wp14), "baseline", eval_groups, sorted(set(eval_groups) - set(train_groups)), time.perf_counter() + 3600)
        np.savez(path, **values)
        torch.save(model.state_dict(), a.out / "models" / (name + ".pt"))
    finally:
        budget["seconds"] += time.perf_counter() - start; budget["runs"].append(dict(name=name, seconds=time.perf_counter() - start))
        w.dump(budget_path, budget); del model; torch.cuda.empty_cache()
    return values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--wp14", type=Path, default=Path("D:/aicup-solar/runs/wp14"))
    p.add_argument("--ext", type=Path, default=Path("D:/aicup-solar/external/infrared-solar-modules/InfraredSolarModules"))
    p.add_argument("--out", type=Path, default=Path("D:/aicup-solar/runs/wp16"))
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    a.out.mkdir(parents=True, exist_ok=True)
    ext_x, ext_y = build_ext(a.ext, a.out)
    print(json.dumps(dict(ext_modules=len(ext_y), ext_positive=int(ext_y.sum()))), flush=True)
    truth, oof = w.load(a)
    folds = yaml.safe_load((w.REPO / "configs/official_split.yaml").read_text())["folds"]
    _, train_groups, labels = w.slices(truth); oof_slices, eval_groups, _ = w.slices(oof)
    scorer = w.ri.SoftHotspot({s.sample_id: s for s in truth}, {s.sample_id: [i.polygon for i in s.instances] for s in oof}, oof_slices)
    z = {m: np.load(a.wp14 / "banks" / ("oof-" + m) / "z.npy") for m in w.MODES}
    thresholds = json.loads(w.SPEC.read_text())["parameters"]["thresholds"]
    models = a.wp14 / "models"
    inner = {"baseline": {k: dict(np.load(models / f"wp14-baseline-inner{k}-s42-v1.npz")) for k in range(3)},
             "ext": {k: train(a, ext_x, ext_y, g, 42, train_groups, labels, eval_groups, f"inner{k}") for k, g in enumerate(folds)}}
    names = ["baseline", "baseline_blob8", "ext", "ext_blob8"]
    combined = {n: {m: np.zeros(len(eval_groups), bool) for m in w.MODES} for n in names}
    rows = []
    for k, held in enumerate(folds):
        allowed = sorted(set(train_groups) - set(held)); ids = w.calibration_ids(truth, allowed); mask = np.isin(eval_groups, held)
        row = dict(fold=k, thresholds={})
        for variant in ["baseline", "ext"]:
            prob = {m: np.zeros(len(eval_groups), np.float32) for m in w.MODES}
            for j in range(3):
                if j == k:
                    continue
                val = next(h for h in range(3) if h not in [j, k]); va = np.isin(eval_groups, folds[val])
                for m in w.MODES:
                    prob[m][va] = inner[variant][j][m][va]
            outer = dict(np.load(models / f"wp14-baseline-outer{k}-s{42 + k}-v1.npz")) if variant == "baseline" else \
                train(a, ext_x, ext_y, allowed, 42 + k, train_groups, labels, eval_groups, f"outer{k}")
            for merge in [False, True]:
                n = variant + ("_blob8" if merge else "")
                t, _ = w.ri.select_threshold(scorer, prob, z, ids, thresholds, merge); row["thresholds"][n] = t
                for m in w.MODES:
                    hit = (outer[m] >= t) | ((z[m] >= 8) if merge else False)
                    combined[n][m][mask] = hit[mask]
        rows.append(row)
    results = {n: {m: scorer.score(h) for m, h in v.items()} for n, v in combined.items()}
    mean = {n: float(np.mean([results[n][m]["f1"] for m in w.MODES[1:]])) for n in names}
    gray = {n: results[n]["gray"]["f1"] for n in names}
    passed = mean["ext"] - mean["baseline"] >= .05 and mean["ext_blob8"] >= .6755 - .005
    summary = dict(recolour_mean=mean, gray=gray, results=results, folds=rows, gate_pass=passed,
                   gpu=json.loads((a.out / "gpu-budget.json").read_text()), ext_classes=dict(positive=sorted(POSITIVE), negative=sorted(NEGATIVE)))
    w.dump(a.out / "summary.json", summary)
    print(json.dumps(dict(recolour_mean=mean, gray=gray, gate_pass=passed)), flush=True)


if __name__ == "__main__":
    main()
