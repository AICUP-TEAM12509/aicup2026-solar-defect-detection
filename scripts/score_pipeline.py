"""Explicit PLACEHOLDER evaluation CLI; never official competition scoring."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from functools import partial
import yaml
from aicup_solar.schema import samples_from_json
from aicup_solar.scoring import (evaluate, placeholder_greedy_iou, placeholder_detection_f1,
                                placeholder_macro_mean, weighted_total)
from aicup_solar.text_pipeline import configured_scorer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["kind"] != "placeholder":
        raise ValueError("Official evaluation adapter is not available")
    scorer = configured_scorer(config["text_scorer"])
    def matched_text(gt, pred, matches):
        eligible = [m for m in matches if gt[m.gt_index].text is not None]
        if not eligible:
            return 0.0
        values = scorer([pred[m.pred_index].text or "" for m in eligible],
                        [gt[m.gt_index].text for m in eligible])
        return float(sum(values)/len(values))
    report = evaluate(samples_from_json(args.truth.read_text(encoding="utf-8")),
        samples_from_json(args.predictions.read_text(encoding="utf-8")),
        matcher=partial(placeholder_greedy_iou, **config["matching"]),
        localization=placeholder_detection_f1, text=matched_text,
        combine=weighted_total(*config["weights"]), aggregate=placeholder_macro_mean,
        scoring_name="placeholder_pipeline", is_placeholder=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["overall"]))

if __name__ == "__main__":
    main()
