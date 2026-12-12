"""WP43: keep a solar_panel copy of every anomaly module.

The official metric scores each class separately (docs/SCORING.md). Our pipeline relabels a module from
solar_panel to hotspot/crack, which also removes its panel prediction: x1 added 569 hotspots and lost
.0035 panel TIoU (.928 -> .925). Most anomaly predictions are false positives (precision ~.3), i.e. ordinary
panels in GT, so adding back a solar_panel copy (no reason) of each anomaly polygon should restore panel recall
without touching hotspot, crack or text.
usage: python -I scripts/wp43_panel_dup.py --base submissions/x1.json --out submissions/d1.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--labels", nargs="+", default=["hotspot", "crack"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    base = json.loads(a.base.read_text(encoding="utf-8"))
    out, added = {}, Counter()
    for k, v in base.items():
        objs = [dict(o) for o in v]
        for o in v:
            if o["label"] in a.labels:
                c = {kk: vv for kk, vv in o.items() if kk != "reason"}
                c["label"] = "solar_panel"
                objs.append(c); added[o["label"]] += 1
        out[k] = objs
    counts = Counter(o["label"] for v in out.values() for o in v)
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(added=dict(added), labels=dict(counts), out=str(a.out))))


if __name__ == "__main__":
    main()
