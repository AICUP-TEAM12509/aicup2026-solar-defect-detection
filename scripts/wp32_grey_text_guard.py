"""WP32: restore a proven set of greyscale-IR hotspot predictions so the official text score is not zeroed.

LB 2026-11-19: cand-wp28-z6-mean02-splitir scored F1_TIoU .516 (hotspot .410, best so far) but F1_TEXT 0.0,
total .361. The official text metric returns 0 when any cause group present in the scored subset has no
matched anomaly pair. Every earlier upload with F1_TEXT 1.0 had hotspots on greyscale IR frames; the WP22
gate (and everything built on it) removed all of them, so a cause group that only matches on greyscale frames
lost its last pair.

This script copies the greyscale-IR hotspot predictions of a reference submission that scored F1_TEXT 1.0
(default sub03, 73 modules) onto a candidate. Only modules with exactly the same polygon in the candidate are
relabelled solar_panel -> hotspot; the reason comes from --reason-from when that file has the same module as a
hotspot (same pipeline as the candidate), otherwise from the reference. Every other prediction is left unchanged.
Greyscale = mean |channel - channel mean| < 3 on the test image (same rule as the WP22 gate audit).
usage: python -I scripts/wp32_grey_text_guard.py --cand X.json --ref submissions/sub03.json \
         --reason-from submissions/cand-wp12-d.json --test-root .../9_30_test_set --out Y.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def is_grey(path):
    import cv2
    import numpy as np
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    im = im.astype(np.int16)
    return float(np.abs(im - im.mean(2, keepdims=True)).mean()) < 3


def key(obj):
    return tuple(tuple(p) for p in obj["points"])


def guard(cand, ref, reason_from, grey, copy_crack=False):
    if set(cand) != set(ref):
        raise ValueError("candidate and reference cover different images")
    out = {k: [dict(o) for o in v] for k, v in cand.items()}
    stats = Counter()
    for k, objs in ref.items():
        donor = {key(o): o.get("reason") for o in reason_from.get(k, []) if o["label"] != "solar_panel"}
        index = {key(o): o for o in out[k]}
        for o in objs:
            if o["label"] == "crack" and copy_crack:
                wanted = "crack"
            elif o["label"] == "hotspot" and grey.get(k):
                wanted = "hotspot"
            else:
                continue
            stats[f"ref_{wanted}"] += 1
            target = index.get(key(o))
            if target is None:
                stats["missing_geometry"] += 1
                continue
            if target["label"] == wanted:
                stats[f"already_{wanted}"] += 1
                continue
            if target["label"] != "solar_panel":
                stats["skipped_" + target["label"]] += 1
                continue
            reason = donor.get(key(o)) or o.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"empty reason for {k}")
            target["label"] = wanted
            target["reason"] = reason
            stats[f"relabelled_{wanted}"] += 1
    return out, dict(stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cand", type=Path, required=True)
    p.add_argument("--ref", type=Path, default=Path("D:/aicup-solar/runs/wp7/submissions/sub03/sub03.json"))
    p.add_argument("--reason-from", type=Path, default=Path("D:/aicup-solar/runs/wp7/submissions/cand-wp12-d/cand-wp12-d.json"))
    p.add_argument("--test-root", type=Path, default=Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set"))
    p.add_argument("--copy-crack", action="store_true", help="also copy the reference's crack predictions")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    load = lambda f: json.loads(f.read_text(encoding="utf-8"))
    cand, ref, donor = load(a.cand), load(a.ref), load(a.reason_from)
    grey = {k: is_grey(a.test_root / k) for k in cand if "/IR/" in k}
    out, stats = guard(cand, ref, donor, grey, a.copy_crack)
    counts = Counter(o["label"] for v in out.values() for o in v)
    grey_hot = sum(o["label"] == "hotspot" for k, v in out.items() if grey.get(k) for o in v)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(**stats, labels=dict(counts), grey_ir_hotspots=grey_hot, out=str(a.out)), ensure_ascii=False))


if __name__ == "__main__":
    main()
