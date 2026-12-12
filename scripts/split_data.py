"""Export one reproducible train/validation fold of OUR internal JSON."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from aicup_solar.schema import samples_from_json, samples_to_json
from aicup_solar.split import grouped_folds

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    payload = args.data.read_bytes()
    samples = samples_from_json(payload.decode("utf-8"))
    folds = grouped_folds(samples, args.n_splits, seed=args.seed)
    if not 0 <= args.fold < len(folds):
        raise ValueError("fold index is outside [0,n_splits)")
    args.output.mkdir(parents=True, exist_ok=False)
    fold = folds[args.fold]
    manifest = dict(source_sha256=hashlib.sha256(payload).hexdigest(), seed=args.seed,
                    n_splits=args.n_splits, fold=args.fold)
    for name, indices in (("train", fold.train_indices), ("val", fold.val_indices)):
        subset = [samples[i] for i in indices]
        (args.output/f"{name}.json").write_text(samples_to_json(subset), encoding="utf-8")
        manifest[name] = [s.sample_id for s in subset]
    (args.output/"split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
