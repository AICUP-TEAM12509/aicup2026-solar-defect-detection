"""Predict to OUR internal JSON, not a competition submission."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import yaml
from aicup_solar.schema import samples_from_json, samples_to_json
from aicup_solar.segmentation import predict

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    samples = samples_from_json(args.data.read_text(encoding="utf-8"))
    predictions = predict(samples, config, args.weights, Path(__file__).resolve().parents[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(samples_to_json(predictions), encoding="utf-8")

if __name__ == "__main__":
    main()
