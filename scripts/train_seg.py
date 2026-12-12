"""Train on OUR internal JSON, not an official data adapter."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import yaml
from aicup_solar.schema import samples_from_json
from aicup_solar.split import grouped_folds
from aicup_solar.segmentation import train

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    samples = samples_from_json(args.data.read_text(encoding="utf-8"))
    split = config["split"]
    fold = grouped_folds(samples, split["n_splits"], seed=split["seed"])[split["fold"]]
    print(json.dumps(train(samples, fold, config, Path(__file__).resolve().parents[1]), indent=2))

if __name__ == "__main__":
    main()
