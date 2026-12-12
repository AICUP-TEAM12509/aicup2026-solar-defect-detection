"""OUR synthetic JSON -> folds -> train -> predict -> placeholder score."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import yaml
from aicup_solar.synthetic import generate_samples
from aicup_solar.schema import samples_to_json
from aicup_solar.split import grouped_folds
from aicup_solar.segmentation import train, predict
from aicup_solar.scoring import (evaluate, placeholder_greedy_iou, placeholder_detection_f1,
    placeholder_exact_text, placeholder_macro_mean, weighted_total)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    samples = generate_samples(12, seed=7)
    (output/"samples.json").write_text(samples_to_json(samples), encoding="utf-8")
    split = config["split"]
    fold = grouped_folds(samples, split["n_splits"], seed=split["seed"])[split["fold"]]
    result = train(samples, fold, config, Path(__file__).resolve().parents[1])
    truth = [samples[i] for i in fold.val_indices]
    (output/"validation.json").write_text(samples_to_json(truth), encoding="utf-8")
    predictions = predict(truth, config, result["weights"], Path(__file__).resolve().parents[1])
    (output/"predictions.json").write_text(samples_to_json(predictions), encoding="utf-8")
    report = evaluate(truth, predictions, matcher=placeholder_greedy_iou,
        localization=placeholder_detection_f1, text=placeholder_exact_text,
        combine=weighted_total(1, 1), aggregate=placeholder_macro_mean,
        scoring_name="placeholder_synthetic_wiring", is_placeholder=True)
    (output/"placeholder-score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(**result, placeholder_score=report["overall"])))

if __name__ == "__main__":
    main()
