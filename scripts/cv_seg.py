"""OOF or nested heldout postprocessing search; placeholder scoring only."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import yaml
from aicup_solar.schema import samples_from_json
from aicup_solar.cross_validation import run_oof, nested_search
from aicup_solar.scoring import (evaluate, placeholder_greedy_iou, placeholder_detection_f1,
    placeholder_exact_text, placeholder_macro_mean, weighted_total)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--mode", choices=["oof", "search"], default="oof")
    a = p.parse_args()
    samples = samples_from_json(a.data.read_text(encoding="utf-8"))
    config = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    repo = Path(__file__).resolve().parents[1]
    def score(truth, predictions):
        return evaluate(truth, predictions, matcher=placeholder_greedy_iou,
            localization=placeholder_detection_f1, text=placeholder_exact_text,
            combine=weighted_total(1, 0), aggregate=placeholder_macro_mean,
            scoring_name="placeholder_postprocess", is_placeholder=True)["overall"]["total"]
    if a.mode == "oof":
        predictions, _, manifest = run_oof(samples, config, repo)
        print(json.dumps(dict(samples=len(predictions), folds=len(manifest["folds"]))))
    else:
        print(json.dumps(nested_search(samples, config, repo, score), indent=2))

if __name__ == "__main__": main()
