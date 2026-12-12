"""WP18: within-G04 image-level crack CV (the group OOF cannot measure crack, see WP17).

G04 holds 310/352 training cracks. Its images are split into 3 fixed folds stratified by
"has crack"; each model trains on every other group plus two G04 folds and predicts the
held-out G04 crops (GT module crops; WP17 showed OOF geometry covers every GT crack at
IoU>=.9, so crop-level counts approximate the official crack F1 on these images).

Metrics per variant: AP (primary, threshold-free), AUC, recall at fixed thresholds, and
the oracle best count-F1 as a ceiling only. Aggregates only.
Use python -I; arrays are memory-mapped from D: so spawned workers do not copy them.
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from aicup_solar import module_cls as mc
import module_cls as cls

GROUP = "G04"


def image_folds(rows, groups, seed=42, k=3):
    """Fixed image-level folds of GROUP, stratified by whether the image has a crack."""
    images = np.unique(rows[groups == GROUP, 0])
    has = {i: False for i in images}
    for (img, _, y), g in zip(rows, groups):
        if g == GROUP and y:
            has[img] = True
    rng = np.random.default_rng(seed); fold = {}
    for flag in (True, False):
        chosen = np.array(sorted(i for i in images if has[i] == flag)); rng.shuffle(chosen)
        for n, img in enumerate(chosen):
            fold[int(img)] = n % k
    return fold


def cluster_folds(rows, groups, hashes, max_bits=8, k=3):
    """Folds of GROUP where near-duplicate frames (phash Hamming <= max_bits, transitive) stay
    together; image-level folds leak (WP18: 60% of G04 frames have a <=4-bit twin in another fold).
    Components are assigned greedily, largest crack count first, to the fold with fewest cracks."""
    images = sorted(set(int(i) for i in rows[groups == GROUP, 0])); cracks = {i: 0 for i in images}
    for (img, _, y), g in zip(rows, groups):
        if g == GROUP and y:
            cracks[int(img)] += 1
    h = np.array([hashes[i] for i in images], dtype=np.uint64)
    x = h[:, None] ^ h[None, :]
    bits = np.unpackbits(x.view(np.uint8).reshape(len(images), len(images), 8), axis=2).sum(2)
    parent = list(range(len(images)))
    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in zip(*np.nonzero(bits <= max_bits)):
        parent[root(a)] = root(b)
    comps = {}
    for n, img in enumerate(images):
        comps.setdefault(root(n), []).append(img)
    order = sorted(comps.values(), key=lambda v: (-sum(cracks[i] for i in v), -len(v), v[0]))
    load = [[0, 0] for _ in range(k)]; fold = {}
    for comp in order:
        c = sum(cracks[i] for i in comp); j = min(range(k), key=lambda q: (load[q][0], load[q][1]))
        for img in comp:
            fold[img] = j
        load[j][0] += c; load[j][1] += len(comp)
    return fold


def best_f1(y, p):
    order = np.argsort(-p); tp = np.cumsum(y[order]); n = np.arange(1, len(y) + 1)
    f1 = 2 * tp / (n + y.sum())
    j = int(np.argmax(f1)); return float(f1[j]), float(p[order][j])



class MemCrops(cls.Crops):
    def __init__(self, path, index, y, length, seed, pos_weight=None):
        super().__init__(None, y, 0., length, seed); self.path = path; self.index = index
        self.pos_p = None if pos_weight is None else pos_weight / pos_weight.sum()

    def __getitem__(self, item):
        if self.x is None:
            self.x = np.load(self.path, mmap_mode="r")
        rng = np.random.default_rng([self.seed, item, int(torch.randint(0, 2**31 - 1, (1,)))])
        if rng.random() < .3:
            k = int(self.pos[rng.choice(len(self.pos), p=self.pos_p)] if self.pos_p is not None else self.pos[rng.integers(len(self.pos))])
        else:
            k = int(self.neg[rng.integers(len(self.neg))])
        return torch.from_numpy(mc.augment(np.asarray(self.x[self.index[k]]), rng, 0.)), torch.tensor(float(self.y[k]))


def sqrt_group_weights(groups_pos):
    """Per-positive weights so each source group's share of positive draws is ∝ sqrt(count)
    (each crack cause lives in one group: G04 conductive, G01 surface, G07 impact)."""
    names, counts = np.unique(groups_pos, return_counts=True); n = dict(zip(names, counts))
    return np.array([np.sqrt(n[g]) / n[g] for g in groups_pos], np.float64)


def ensure_npy(root, tag, out):
    """Unpack x from the npz once into a .npy so it can be memory-mapped."""
    path = out / f"EO{tag}-x.npy"; meta = out / f"EO{tag}-meta.npz"
    if not path.exists():
        data = np.load(root / "cls" / f"EO{tag}-gt-crops.npz")
        np.save(path, data["x"]); np.savez(meta, rows=data["rows"], groups=data["groups"])
    m = np.load(meta); return path, m["rows"], m["groups"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--out", type=Path, default=Path("D:/aicup-solar/runs/wp18"))
    p.add_argument("--variants", nargs="+", default=["", "-hr"], help="crop tags: '' = 96x160, '-hr' = 192x320 (production EO, configs/pipeline.yaml)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=["image", "cluster"], default="cluster", help="image-level folds leak near-duplicate frames")
    p.add_argument("--balance", choices=["none", "sqrt"], default="none", help="positive sampling across source groups")
    p.add_argument("--final", action="store_true", help="train one model on all training crops and save it")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    a.out.mkdir(parents=True, exist_ok=True)
    hp = SimpleNamespace(epochs=12, iters=300, batch=64, lr=5e-4, workers=4, arch="resnet34")
    summary = {}; suffix = "" if a.balance == "none" else "-" + a.balance

    def dataset(path, index, y, groups, seed):
        w = sqrt_group_weights(groups[index][y[index] == 1]) if a.balance == "sqrt" else None
        return MemCrops(path, index, y[index], hp.iters * hp.batch, seed, w)

    for tag in a.variants:
        path, rows, groups = ensure_npy(a.root, tag, a.out)
        y = rows[:, 2].astype(np.int64)
        if a.final:
            from aicup_solar.gpu_guard import require_idle
            require_idle()
            model = cls.fit_model(None, None, hp, a.seed, dataset=dataset(path, np.arange(len(y)), y, groups, a.seed))
            torch.save(model.state_dict(), a.out / f"EO{tag}{suffix}-final-s{a.seed}.pt"); continue
        if a.split == "image":
            fold = image_folds(rows, groups)
        else:
            from module_split import load_samples
            samples, _ = load_samples(a.root, "EO"); ph = np.load(a.root / "training-phash.npz")
            lookup = dict(zip(ph["ids"], ph["hashes"]))
            fold = cluster_folds(rows, groups, {int(i): lookup[samples[int(i)].sample_id] for i in set(rows[groups == GROUP, 0])})
        g04 = groups == GROUP; f = np.array([fold.get(int(i), -1) for i in rows[:, 0]])
        pred = np.full(len(y), np.nan, np.float32); per = []
        for k in range(3):
            name = a.out / f"g04cv{tag}{suffix}-{'' if a.split == 'image' else 'cl-'}f{k}-s{a.seed}.npy"
            held = g04 & (f == k)
            if name.exists():
                pred[held] = np.load(name)
                continue
            from aicup_solar.gpu_guard import require_idle
            require_idle()
            train = ~held; index = np.flatnonzero(train)
            start = time.perf_counter()
            model = cls.fit_model(None, None, hp, a.seed + k, dataset=dataset(path, index, y, groups, a.seed + k))
            x = np.load(path, mmap_mode="r"); ev = np.flatnonzero(held)
            out = np.concatenate([cls.predict(model, np.ascontiguousarray(x[ev[s:s + 512]])) for s in range(0, len(ev), 512)])
            np.save(name, out); pred[held] = out; del model; torch.cuda.empty_cache()
            print(json.dumps(dict(variant=tag, fold=k, seconds=round(time.perf_counter() - start))), flush=True)
        for k in range(3):
            held = g04 & (f == k)
            per.append(dict(fold=k, positives=int(y[held].sum()), modules=int(held.sum()), ap=float(average_precision_score(y[held], pred[held])),
                            best_f1_ceiling=best_f1(y[held], pred[held])[0]))
        m = g04 & (f >= 0)
        f1, t = best_f1(y[m], pred[m])
        # AP is the primary, threshold-free metric; best F1 is an oracle-threshold ceiling, not an estimate.
        summary[tag or "base"] = dict(folds=per, ap=float(average_precision_score(y[m], pred[m])), auc=float(roc_auc_score(y[m], pred[m])),
                                      best_f1_ceiling=f1, ceiling_threshold=t, recall_at={str(q): float((pred[m][y[m] == 1] >= q).mean()) for q in (.5, .1, .02)})
        print(json.dumps({tag or "base": {k: v for k, v in summary[tag or "base"].items() if k != "folds"}}), flush=True)
    if a.final:
        return
    (a.out / f"summary-{a.split}{suffix}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
