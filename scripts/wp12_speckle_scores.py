"""WP12: training-free EO shatter scores. train -> per-source AP and F1 by threshold; test -> scores json."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from aicup_solar import eo_speckle, module_cache  # noqa: E402
from aicup_solar.schema import samples_from_json  # noqa: E402


def read_rgb(sample):
    path = sample.images["image"].uri.split("rgbfile:", 1)[1]
    return cv2.cvtColor(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def average_precision(y, s):
    y = y[np.argsort(-s, kind="stable")]
    return float((np.cumsum(y)[y == 1] / (np.flatnonzero(y == 1) + 1)).mean()) if y.any() else float("nan")


def train(a):
    samples = [s for s in samples_from_json((a.root / "prepared/train.json").read_text(encoding="utf-8")) if s.metadata["modality"] == "EO"]
    g, y, z = [], [], []
    for s in samples:
        cracks = [i.polygon for i in s.instances if i.label == "crack"]
        polys, labels = [], []
        for i in s.instances:
            if i.label == "solar_panel" and any(i.polygon.intersection(c).area > .5 * min(i.polygon.area, c.area) for c in cracks):
                continue
            polys.append(i.polygon); labels.append(i.label == "crack")
        if max((p.area for p in polys), default=0) < eo_speckle.MIN_SHORT_SIDE ** 2:
            scores = np.full(len(polys), np.nan, np.float32)  # no module can be large enough
        else:
            scores = eo_speckle.module_scores(read_rgb(s), polys)
        g += [s.group_id] * len(polys); y += labels; z += scores.tolist()
    g, y, z = np.array(g), np.array(y, int), np.array(z, np.float32)
    scored = np.isfinite(z); z = np.where(scored, z, -1e9)
    report = dict(modules=len(y), cracks=int(y.sum()), scored=int(scored.sum()), cracks_scored=int(y[scored].sum()))
    for k in sorted(set(g[y == 1])):
        m = g == k
        report[k] = dict(cracks=int(y[m].sum()), ap=average_precision(y[m], z[m]))
    for t in a.thresholds:
        p = z >= t
        report[f"t{t:g}"] = dict(pred=int(p.sum()), tp=int((p & (y == 1)).sum()), f1=float(2 * (p & (y == 1)).sum() / (p.sum() + y.sum())),
                                 false_by_group={k: int((p & (y == 0) & (g == k)).sum()) for k in sorted(set(g[p & (y == 0)]))})
    print(json.dumps(report, indent=1))


def test(a):
    samples, _, _, _ = module_cache.loads(a.cache.read_text(encoding="utf-8"))
    out, counts = {}, dict(images=0, scored_modules=0, **{f"t{t:g}": 0 for t in a.thresholds})
    for s in samples:
        if s.metadata["modality"] != "EO":
            continue
        polys = [i.polygon for i in s.instances]
        if max((p.area for p in polys), default=0) < eo_speckle.MIN_SHORT_SIDE ** 2:
            scores = np.full(len(polys), np.nan, np.float32)
        else:
            scores = eo_speckle.module_scores(read_rgb(s), polys)
        ok = np.isfinite(scores)
        out[s.sample_id] = dict(colour=False, z=np.where(ok, scores, -1e9).tolist(), small=(~ok).tolist())
        counts["images"] += bool(ok.any()); counts["scored_modules"] += int(ok.sum())
        for t in a.thresholds:
            counts[f"t{t:g}"] += int((scores[ok] >= t).sum())
    dest = a.root.parent / "wp12"; dest.mkdir(exist_ok=True)
    (dest / "test-speckle-scores.json").write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "test"])
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--cache", type=Path, default=Path("D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json"))
    p.add_argument("--thresholds", type=float, nargs="+", default=[4, 6, 8, 10, 12, 15, 20])
    a = p.parse_args()
    {"train": train, "test": test}[a.mode](a)
