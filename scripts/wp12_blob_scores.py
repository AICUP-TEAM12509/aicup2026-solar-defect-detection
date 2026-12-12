"""WP12: training-free IR hot-blob scores.

train: per-module scores on training GT polygons -> per-group AP / recall table (stdout JSON)
test:  per-module scores on the cached test geometry -> npz on the data drive (no labels involved)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from aicup_solar import ir_blob, module_cache  # noqa: E402
from aicup_solar.schema import samples_from_json  # noqa: E402
from aicup_solar.detector_fusion import geometry_digest  # noqa: E402


def read_rgb(sample):
    path = sample.images["image"].uri.split("rgbfile:", 1)[1]
    return cv2.cvtColor(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def is_colour(rgb):
    fg = rgb.max(2) > 10
    if not fg.any():
        return False
    spread = rgb.max(2).astype(int) - rgb.min(2).astype(int)
    return float((spread[fg] > 10).mean()) > .1


def average_precision(y, s):
    order = np.argsort(-s, kind="stable")
    y = y[order]
    hits = np.cumsum(y)
    return float((hits[y == 1] / (np.flatnonzero(y == 1) + 1)).mean()) if y.any() else float("nan")


def train(a):
    samples = [s for s in samples_from_json((a.root / "prepared/train.json").read_text(encoding="utf-8")) if s.metadata["modality"] == "IR"]
    rows = []
    for s in samples:
        polys, labels = [], []
        hot = [i.polygon for i in s.instances if i.label == "hotspot"]
        for i in s.instances:
            if i.label == "solar_panel" and any(i.polygon.intersection(h).area > .5 * min(i.polygon.area, h.area) for h in hot):
                continue  # the same module annotated twice; keep the hotspot copy
            polys.append(i.polygon); labels.append(i.label == "hotspot")
        sc = ir_blob.module_scores(read_rgb(s), polys)
        for j in range(len(polys)):
            rows.append((s.group_id, s.sample_id, int(labels[j]), float(sc["z"][j]), float(sc["area"][j]), float(sc["excess"][j]), len(polys)))
    groups = np.array([r[0] for r in rows]); y = np.array([r[2] for r in rows]); z = np.array([r[3] for r in rows])
    report = {}
    for g in sorted(set(groups)) + ["ALL"]:
        m = np.ones(len(rows), bool) if g == "ALL" else groups == g
        item = dict(modules=int(m.sum()), hot=int(y[m].sum()), ap=average_precision(y[m], z[m]))
        for t in a.thresholds:
            p = z[m] >= t
            item[f"z>={t}"] = dict(pred=int(p.sum()), tp=int((p & (y[m] == 1)).sum()))
        report[g] = item
    print(json.dumps(report, indent=1))
    out = a.root.parent / "wp12"; out.mkdir(exist_ok=True)
    (out / "train-blob-rows.json").write_text(json.dumps(rows), encoding="utf-8")


def test(a):
    samples, raw, _, _ = module_cache.loads(a.cache.read_text(encoding="utf-8"))
    out = {}
    stats = {}
    for s in samples:
        if s.metadata["modality"] != "IR":
            continue
        rgb = read_rgb(s)
        sc = ir_blob.module_scores(rgb, [i.polygon for i in s.instances])
        colour = is_colour(rgb)
        out[s.sample_id] = dict(colour=colour, z=sc["z"].tolist(), area=sc["area"].tolist(), excess=sc["excess"].tolist(), small=sc["small"].tolist(),geometry_sha256=geometry_digest([dict(wkb=i.polygon.wkb_hex) for i in s.instances]))
        key = "colour" if colour else "grey"
        st = stats.setdefault(key, dict(images=0, modules=0, **{f"z>={t}": 0 for t in a.thresholds}))
        st["images"] += 1; st["modules"] += len(sc["z"])
        for t in a.thresholds:
            st[f"z>={t}"] += int((sc["z"] >= t).sum())
    dest = a.root.parent / "wp12"; dest.mkdir(exist_ok=True)
    (dest / "test-blob-scores.json").write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "test"])
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--cache", type=Path, default=Path("D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json"))
    p.add_argument("--thresholds", type=float, nargs="+", default=[6, 8, 10, 15, 20, 30])
    a = p.parse_args()
    {"train": train, "test": test}[a.mode](a)
