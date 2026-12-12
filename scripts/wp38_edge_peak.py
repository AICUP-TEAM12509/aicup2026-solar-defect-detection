"""WP38: test the hypothesis that colour-frame hotspot predictions whose hottest pixel sits in the long-edge band of
the module (junction box / frame heating) are mostly false positives.

On the 200 colour IR test frames, 73% of plain modules have their hottest pixel at short-axis position >= .75
(edge band), and so do 67% of our predicted hotspots, which suggests many predictions are the ordinary edge
peak rather than a hot cell. This script relabels those hotspot predictions back to solar_panel (keeping the
geometry), leaves greyscale IR, EO, cracks and every other object unchanged, so the text-guard structure stays.
The rule is fixed from image statistics only (no test labels); the LB decides whether it holds.
usage: python -I scripts/wp38_edge_peak.py --base submissions/a15.json --edge 0.75 --out submissions/e1.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def peak_position(index, points, contrast=False):
    """Return (long-axis, short-axis) |offset| of the hottest pixel, normalised to the half side lengths;
    with contrast=True also the peak minus the module median temperature index."""
    import cv2
    import numpy as np
    pts = np.asarray(points, np.float32)
    m = np.zeros(index.shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return None
    j = index[ys, xs].argmax()
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    a = np.deg2rad(ang); u = np.array([np.cos(a), np.sin(a)]); v = np.array([-np.sin(a), np.cos(a)])
    if w < h:
        u, v, w, h = v, u, h, w
    d = np.array([xs[j] - cx, ys[j] - cy])
    pos = (abs(d @ u) / (w / 2), abs(d @ v) / (h / 2))
    if contrast:
        vals = index[ys, xs]
        return (*pos, float(vals[j]) - float(np.median(vals)))
    return pos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--edge", type=float, default=.75)
    p.add_argument("--curve", type=Path, default=Path("D:/aicup-solar/runs/wp26/test_palette_curve.npy"))
    p.add_argument("--test-root", type=Path, default=Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set"))
    p.add_argument("--add-interior", type=float, default=None,
                   help="also relabel colour-frame solar_panel modules whose hottest pixel is interior "
                        "(both axes < --edge) and exceeds the module median temperature index by this much")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    import cv2
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from wp37_warm_module import temperature_index
    curve = np.load(a.curve)
    base = json.loads(a.base.read_text(encoding="utf-8"))
    out = {k: [dict(o) for o in v] for k, v in base.items()}
    stats = Counter()
    reasons = Counter(o["reason"] for k, v in base.items() if "/IR/" in k for o in v if o["label"] == "hotspot")
    for k in base:
        if "/IR/" not in k or (a.add_interior is None and not any(o["label"] == "hotspot" for o in base[k])):
            continue
        bgr = cv2.imdecode(np.fromfile(str(a.test_root / k), np.uint8), cv2.IMREAD_COLOR)
        if np.abs(bgr.astype(np.int16) - bgr.mean(2, keepdims=True)).mean() < 3:
            continue
        idx = temperature_index(bgr, curve)
        frame_reason = Counter(o["reason"] for o in base[k] if o["label"] == "hotspot").most_common(1)
        for o in out[k]:
            if o["label"] == "hotspot":
                stats["colour_hotspots"] += 1
                pos = peak_position(idx, o["points"])
                if pos is not None and pos[1] >= a.edge:
                    o["label"] = "solar_panel"; o.pop("reason", None); stats["dropped_edge"] += 1
            elif o["label"] == "solar_panel" and a.add_interior is not None:
                pos = peak_position(idx, o["points"], contrast=True)
                if pos is not None and pos[0] < a.edge and pos[1] < a.edge and pos[2] >= a.add_interior:
                    o["label"] = "hotspot"
                    o["reason"] = (frame_reason or reasons.most_common(1))[0][0]
                    stats["added_interior"] += 1
    counts = Counter(o["label"] for v in out.values() for o in v)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(**stats, labels=dict(counts), out=str(a.out))))


if __name__ == "__main__":
    main()
