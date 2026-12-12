"""WP19: synthetic EO cracks, judged by transfer to crack types never seen in training.

Each crack cause lives in one group (G04 conductive, G01 surface, G07 impact; WP17). So a
real test of "does augmentation teach crack in general" is: train on everything except
G01 and G07 (only G04 cracks remain), then measure AP on the held-out G01 and G07 crops.
Control = same recipe without synthetic positives. Pre-declared gate: G01 AP +.05 and
G07 AP not lower. Aggregates only; python -I; artifacts on D:.
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from aicup_solar import module_cls as mc
import module_cls as cls
import wp18_g04_crack_cv as w18

HELD = ("G01", "G07")


def module_box(h, w, margin=mc.MARGIN):
    ih, iw = round(h / (1 + 2 * margin)), round(w / (1 + 2 * margin))
    return (h - ih) // 2, (w - iw) // 2, ih, iw


def paint_chips(crop, rng):
    """Bright chips/spots on the glass (what real surface cracks look like at drone scale)."""
    h, w = crop.shape[:2]; top, left, ih, iw = module_box(h, w); scale = ih / 128
    mask = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(1, 6))):
        c = (int(left + rng.uniform(.05, .95) * iw), int(top + rng.uniform(.05, .95) * ih))
        axes = (max(1, int(rng.uniform(1.5, 6) * scale)), max(1, int(rng.uniform(1.5, 6) * scale)))
        cv2.ellipse(mask, c, axes, rng.uniform(0, 180), 0, 360, float(rng.uniform(.6, 1)), -1, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(.5, 1.2))[..., None]
    img = crop.astype(np.float32); white = rng.uniform(215, 255)
    return np.clip(img * (1 - mask) + white * mask, 0, 255).astype(np.uint8)


def paint_shatter(crop, rng):
    """Irregular darkened shattered patch with speckle (impact-like)."""
    h, w = crop.shape[:2]; top, left, ih, iw = module_box(h, w); scale = ih / 128
    mask = np.zeros((h, w), np.float32)
    c = (int(left + rng.uniform(.15, .85) * iw), int(top + rng.uniform(.15, .85) * ih))
    for _ in range(int(rng.integers(2, 5))):  # union of jittered ellipses = irregular blob
        cc = (c[0] + int(rng.normal(0, 8 * scale)), c[1] + int(rng.normal(0, 8 * scale)))
        cv2.ellipse(mask, cc, (int(rng.uniform(8, 30) * scale), int(rng.uniform(6, 22) * scale)), rng.uniform(0, 180), 0, 360, 1., -1)
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(2, 5) * scale)[..., None] * rng.uniform(.4, .8)
    img = crop.astype(np.float32); dark = img.mean((0, 1)) * rng.uniform(.25, .6)
    speckle = rng.normal(0, rng.uniform(10, 35), (h, w, 1)).astype(np.float32)
    out = img * (1 - mask) + (dark + speckle) * mask
    spots = (rng.random((h, w, 1)) < rng.uniform(.002, .01)) & (mask > .2)
    out = np.where(spots, rng.uniform(200, 255), out)
    return np.clip(out, 0, 255).astype(np.uint8)


def paint_crack(crop, rng):
    """Mixture of synthetic defect styles: chips 45%, shatter 35%, line cracks 20%."""
    r = rng.random()
    if r < .45:
        return paint_chips(crop, rng)
    if r < .8:
        return paint_shatter(crop, rng)
    return paint_lines(crop, rng)


def paint_lines(crop, rng):
    """Draw a thin branching crack or an impact star inside the module area of a crop."""
    h, w = crop.shape[:2]; top, left, ih, iw = module_box(h, w); scale = ih / 128
    mask = np.zeros((h, w), np.float32)
    def walk(x, y, angle, segments):
        pts = [(x, y)]
        for _ in range(segments):
            angle += rng.normal(0, .5); step = rng.uniform(8, 40) * scale
            x = float(np.clip(x + step * np.cos(angle), left, left + iw - 1)); y = float(np.clip(y + step * np.sin(angle), top, top + ih - 1))
            pts.append((x, y))
        return pts
    x0, y0 = left + rng.uniform(.1, .9) * iw, top + rng.uniform(.1, .9) * ih
    thick = max(1, int(round(rng.uniform(1, 2.5) * scale)))
    if rng.random() < .3:  # impact: rays from one point
        for a in rng.uniform(0, 2 * np.pi, int(rng.integers(4, 9))):
            cv2.polylines(mask, [np.int32(walk(x0, y0, a, int(rng.integers(1, 3))))], False, 1., thick, cv2.LINE_AA)
    else:  # surface/micro crack: random walk with branches
        pts = walk(x0, y0, rng.uniform(0, 2 * np.pi), int(rng.integers(2, 7)))
        cv2.polylines(mask, [np.int32(pts)], False, 1., thick, cv2.LINE_AA)
        for _ in range(int(rng.integers(0, 3))):
            p = pts[int(rng.integers(len(pts)))]
            cv2.polylines(mask, [np.int32(walk(p[0], p[1], rng.uniform(0, 2 * np.pi), int(rng.integers(1, 4))))], False, 1., max(1, thick - 1), cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(.4, 1.0))[..., None] * rng.uniform(.5, .9)
    img = crop.astype(np.float32)
    tone = img.mean((0, 1)) * (rng.uniform(.2, .55) if rng.random() < .8 else rng.uniform(1.4, 1.9))  # mostly dark, sometimes bright
    return np.clip(img * (1 - mask) + tone * mask, 0, 255).astype(np.uint8)


class SynthCrops(w18.MemCrops):
    """Positive draws: with probability synth, a negative crop with a painted crack."""
    def __init__(self, path, index, y, length, seed, synth):
        super().__init__(path, index, y, length, seed); self.synth = synth

    def __getitem__(self, item):
        if self.x is None:
            self.x = np.load(self.path, mmap_mode="r")
        rng = np.random.default_rng([self.seed, item, int(torch.randint(0, 2**31 - 1, (1,)))])
        if rng.random() < .3:
            if rng.random() < self.synth:
                crop = paint_crack(np.asarray(self.x[self.index[int(self.neg[rng.integers(len(self.neg))])]]), rng)
            else:
                crop = np.asarray(self.x[self.index[int(self.pos[rng.integers(len(self.pos))])]])
            label = 1.
        else:
            crop = np.asarray(self.x[self.index[int(self.neg[rng.integers(len(self.neg))])]]); label = 0.
        return torch.from_numpy(mc.augment(crop, rng, 0.)), torch.tensor(label)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--wp18", type=Path, default=Path("D:/aicup-solar/runs/wp18"))
    p.add_argument("--out", type=Path, default=Path("D:/aicup-solar/runs/wp19"))
    p.add_argument("--tag", default="-hr")
    p.add_argument("--synth", type=float, nargs="+", default=[0., .5])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--final", action="store_true", help="train on all groups and save the checkpoint")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    a.out.mkdir(parents=True, exist_ok=True)
    path, rows, groups = w18.ensure_npy(a.root, a.tag, a.wp18)
    y = rows[:, 2].astype(np.int64); held = np.isin(groups, HELD); train = np.flatnonzero(~held)
    hp = SimpleNamespace(epochs=12, iters=300, batch=64, lr=5e-4, workers=4, arch="resnet34")
    if a.final:  # one model on every training group, synthetic share max(a.synth)
        from aicup_solar.gpu_guard import require_idle
        require_idle(); s = max(a.synth); every = np.arange(len(y))
        model = cls.fit_model(None, None, hp, a.seed, dataset=SynthCrops(path, every, y, hp.iters * hp.batch, a.seed, s))
        torch.save(model.state_dict(), a.out / f"EO{a.tag}-synth{s:g}-final-s{a.seed}.pt"); return
    summary = {}
    for s in a.synth:
        name = a.out / f"pred{a.tag}-synth{s:g}-s{a.seed}.npy"
        if name.exists():
            pred = np.load(name)
        else:
            from aicup_solar.gpu_guard import require_idle
            require_idle(); start = time.perf_counter()
            model = cls.fit_model(None, None, hp, a.seed, dataset=SynthCrops(path, train, y[train], hp.iters * hp.batch, a.seed, s))
            x = np.load(path, mmap_mode="r"); ev = np.flatnonzero(held)
            pred = np.concatenate([cls.predict(model, np.ascontiguousarray(x[ev[i:i + 512]])) for i in range(0, len(ev), 512)])
            np.save(name, pred); del model; torch.cuda.empty_cache()
            print(json.dumps(dict(synth=s, seconds=round(time.perf_counter() - start))), flush=True)
        g = groups[held]; yy = y[held]; row = {}
        for grp in HELD:
            m = g == grp
            row[grp] = dict(positives=int(yy[m].sum()), modules=int(m.sum()), ap=float(average_precision_score(yy[m], pred[m])),
                            auc=float(roc_auc_score(yy[m], pred[m])), best_f1_ceiling=w18.best_f1(yy[m], pred[m])[0],
                            recall_at_0_1=float((pred[m][yy[m] == 1] >= .1).mean()))
        summary[f"synth{s:g}"] = row; print(json.dumps({f"synth{s:g}": row}), flush=True)
    c, t = summary.get("synth0"), summary.get(f"synth{max(a.synth):g}")
    if c and t and c is not t:
        summary["gate_pass"] = t["G01"]["ap"] - c["G01"]["ap"] >= .05 and t["G07"]["ap"] >= c["G07"]["ap"]
    (a.out / f"summary{a.tag}-s{a.seed}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(dict(gate_pass=summary.get("gate_pass"))))


if __name__ == "__main__":
    main()
