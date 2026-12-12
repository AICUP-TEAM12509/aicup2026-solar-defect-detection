"""WP17 A: EO crack recall diagnosis on OOF geometry (CPU, aggregates only).

Prints/saves only counts and rates: no sample IDs, coordinates, pixels or reason strings.
Use python -I. Output summary goes to D: (outside the repo).
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src")]
import numpy as np
import yaml
from aicup_solar.schema import samples_from_json
from aicup_solar import crack_audit as ca


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--out", type=Path, default=Path("D:/aicup-solar/runs/wp17/audit-A.json"))
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    spec = json.loads((REPO / "configs/experiments/linick-wp17-crack-audit.json").read_text())["parameters"]
    truth = {s.sample_id: s for s in samples_from_json((a.root / "prepared/train.json").read_text(encoding="utf-8")) if s.metadata["modality"] == "EO"}
    oof = [s for s in samples_from_json((a.root / "pipeline/oof-best.json").read_text(encoding="utf-8")) if s.metadata["modality"] == "EO"]
    if {s.sample_id for s in oof} != set(truth):
        raise ValueError("OOF coverage mismatch")
    folds = yaml.safe_load((REPO / "configs/official_split.yaml").read_text())["folds"]
    fold_of = {g: k for k, gs in enumerate(folds) for g in gs}
    result = dict(thresholds={})
    for t in spec["score_threshold_diagnostics"]:
        rows = [r for s in oof for r in ca.diagnostic_rows(truth[s.sample_id], s, t, fold_of[s.group_id])]
        entry = dict(branch=ca.branch(rows, spec["clear_small_recall_gap"]))
        for key in ["fold", "group", "cause"]:
            buckets = defaultdict(list)
            for r in rows:
                buckets[str(r[key])].append(r)
            entry["by_" + key] = {k: ca.summarize(v) for k, v in sorted(buckets.items())}
        cov = [r["max_covered_probability"] for r in rows if r["geometry_covered"]]
        entry["covered_probability_quantiles"] = {q: float(np.quantile(cov, q)) for q in [.1, .25, .5, .75, .9]} if cov else None
        iou = np.array([r["best_geometry_iou"] for r in rows])
        entry["best_iou_histogram"] = {f"{lo:.1f}-{lo + .1:.1f}": int(((iou >= lo) & (iou < lo + .1 + (lo >= .9))).sum()) for lo in np.arange(0, 1, .1)}
        sides = np.array([r["short_side"] for r in rows])
        entry["gt_short_side_quantiles"] = {q: float(np.quantile(sides, q)) for q in [.1, .25, .5, .75, .9]}
        result["thresholds"][str(t)] = entry
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for t, e in result["thresholds"].items():
        b = e["branch"]
        print(json.dumps(dict(threshold=t, selected=b["selected"], all=b["all"], small_hard=b["small"]["hard_recall"], large_hard=b["large"]["hard_recall"], median_side=b["median_crack_short_side"])))


if __name__ == "__main__":
    main()
