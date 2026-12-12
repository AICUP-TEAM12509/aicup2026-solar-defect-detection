"""WP42: e1 (WP38) showed the colour-frame hotspot predictions whose hottest pixel sits in the long-edge band are
*more* precise than the interior ones (removing them dropped hotspot .412 -> .231). So instead of removing them,
add the extra hotspots of a lower detector threshold only when their peak is in the edge band (or only when it is
interior, as the control).

Both files must share geometry (same pipeline, different detector threshold); only labels differ.
The rule uses image statistics only (no test labels); the LB decides.
usage: python -I scripts/wp42_edge_add.py --base submissions/a15.json --extra submissions/a05.json --out submissions/x1.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--extra", type=Path, required=True)
    p.add_argument("--edge", type=float, default=.75)
    p.add_argument("--keep", choices=["edge", "interior"], default="edge")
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
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from wp37_warm_module import temperature_index
    from wp38_edge_peak import peak_position
    curve = np.load(a.curve)
    base = json.loads(a.base.read_text(encoding="utf-8"))
    extra = json.loads(a.extra.read_text(encoding="utf-8"))
    if base.keys() != extra.keys() or any(
            len(base[k]) != len(extra[k]) or any(x["points"] != y["points"] for x, y in zip(base[k], extra[k]))
            for k in base):
        raise ValueError("base and extra must share geometry")
    out = {k: [dict(o) for o in v] for k, v in base.items()}
    stats = Counter()
    for k in base:
        cand = [i for i, (x, y) in enumerate(zip(base[k], extra[k])) if y["label"] == "hotspot" and x["label"] != "hotspot"]
        if not cand:
            continue
        stats["candidates"] += len(cand)
        bgr = cv2.imdecode(np.fromfile(str(a.test_root / k), np.uint8), cv2.IMREAD_COLOR)
        if np.abs(bgr.astype(np.int16) - bgr.mean(2, keepdims=True)).mean() < 3:
            stats["skipped_grey"] += len(cand)
            continue
        idx = temperature_index(bgr, curve)
        for i in cand:
            pos = peak_position(idx, extra[k][i]["points"])
            if pos is None:
                continue
            if (pos[1] >= a.edge) == (a.keep == "edge"):
                out[k][i] = dict(extra[k][i]); stats["added"] += 1
    counts = Counter(o["label"] for v in out.values() for o in v)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(**stats, labels=dict(counts), out=str(a.out))))


if __name__ == "__main__":
    main()
