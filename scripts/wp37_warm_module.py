"""WP37: test the 'whole module warmer than its neighbours' hotspot hypothesis on colour IR test frames.

LB evidence: hotspot additions from spot detectors (PV-HSD style) are only ~35-40% precise on the test colour
frames, so the competition hotspot definition may differ. This script scores every module on a colour (ironbow)
IR frame by its mean temperature index (palette inverted with runs/wp26/test_palette_curve.npy, inner 80% of the
polygon) as a robust z against the other modules of the same frame, and relabels solar_panel -> hotspot where
z >= --z. Greyscale frames, EO frames and existing anomalies are untouched, so the text-guard structure of the
base submission is preserved. No test labels are used; the rule is fixed before any upload.
usage: python -I scripts/wp37_warm_module.py --base submissions/a15.json --z 4 --out submissions/h4.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def temperature_index(bgr, curve):
    import numpy as np
    rgb = bgr[..., ::-1].reshape(-1, 3).astype(np.float32)
    # nearest palette entry, in chunks to bound memory
    out = np.empty(len(rgb), np.int16)
    c = curve.astype(np.float32)
    for s in range(0, len(rgb), 65536):
        d = ((rgb[s:s + 65536, None, :] - c[None]) ** 2).sum(2)
        out[s:s + 65536] = d.argmin(1)
    return out.reshape(bgr.shape[:2])


def module_z(index, fg, polys):
    import cv2
    import numpy as np
    from shapely import affinity
    means = []
    for p in polys:
        q = affinity.scale(p, .8, .8)
        m = np.zeros(index.shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(q.exterior.coords)).astype(np.int32)], 1)
        m = m.astype(bool) & fg
        means.append(float(index[m].mean()) if m.sum() >= 20 else np.nan)
    v = np.array(means)
    ok = np.isfinite(v)
    if ok.sum() < 8:
        return np.full(len(v), np.nan)
    # Frames carry large temperature gradients, so compare each module with its 6 nearest neighbours.
    c = np.array([[q.centroid.x, q.centroid.y] for q in polys])
    d = np.full(len(v), np.nan)
    idx = np.flatnonzero(ok)
    for i in idx:
        dist = np.hypot(*(c[idx] - c[i]).T)
        near = idx[np.argsort(dist)[1:7]]
        d[i] = v[i] - np.median(v[near])
    mad = np.median(np.abs(d[ok] - np.median(d[ok]))) * 1.4826
    return d / max(mad, 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--z", type=float, required=True)
    p.add_argument("--curve", type=Path, default=Path("D:/aicup-solar/runs/wp26/test_palette_curve.npy"))
    p.add_argument("--test-root", type=Path, default=Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    import cv2
    import numpy as np
    from shapely.geometry import Polygon
    curve = np.load(a.curve)
    base = json.loads(a.base.read_text(encoding="utf-8"))
    out = {k: [dict(o) for o in v] for k, v in base.items()}
    colour_reasons = Counter()
    frames = []
    for k in base:
        if "/IR/" not in k:
            continue
        bgr = cv2.imdecode(np.fromfile(str(a.test_root / k), np.uint8), cv2.IMREAD_COLOR)
        if np.abs(bgr.astype(np.int16) - bgr.mean(2, keepdims=True)).mean() < 3:
            continue  # greyscale frame: leave as is
        frames.append((k, bgr))
        colour_reasons.update(o["reason"] for o in base[k] if o["label"] == "hotspot")
    reason = colour_reasons.most_common(1)[0][0]
    stats = Counter(); zs_hot = []
    for k, bgr in frames:
        idx = temperature_index(bgr, curve); fg = bgr.max(2) > 10
        polys = [Polygon(o["points"]) for o in out[k]]
        z = module_z(idx, fg, polys)
        for o, zz in zip(out[k], z):
            if o["label"] == "hotspot" and np.isfinite(zz):
                zs_hot.append(zz)
            if o["label"] == "solar_panel" and np.isfinite(zz) and zz >= a.z:
                o["label"] = "hotspot"; o["reason"] = reason; stats["added"] += 1
    stats["colour_frames"] = len(frames)
    zs_hot = np.array(zs_hot)
    counts = Counter(o["label"] for v in out.values() for o in v)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(**stats, labels=dict(counts), existing_colour_hotspot_z=dict(n=len(zs_hot), median=round(float(np.median(zs_hot)), 2), ge4=int((zs_hot >= 4).sum())), out=str(a.out))))


if __name__ == "__main__":
    main()
