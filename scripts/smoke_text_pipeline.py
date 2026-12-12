"""Real synthetic paired-crop LoRA -> inference -> placeholder text scoring.

Each stage is isolated to release CUDA allocations. Uses official weights only.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import yaml
from aicup_solar.synthetic import generate_samples
from aicup_solar.schema import samples_to_json, samples_from_json
from aicup_solar.split import grouped_folds

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["2B", "4B", "8B"], default="2B")
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = args.root/"runs"/f"wp3-text-smoke-{args.size}-{time.time_ns()}"
    output.mkdir(parents=True)
    samples = generate_samples(12, seed=7)
    fold = grouped_folds(samples, 3, seed=42)[0]
    training = [samples[i] for i in fold.train_indices]
    validation = [samples[i] for i in fold.val_indices][:1]
    (output/"train.json").write_text(samples_to_json(training), encoding="utf-8")
    (output/"val.json").write_text(samples_to_json(validation), encoding="utf-8")
    config = yaml.safe_load((repo/"configs/text_vlm.yaml").read_text(encoding="utf-8"))
    config.update(output=str(output/"adapter"), ledger=str(output/"ledger.jsonl"))
    config["vlm"].update(size=args.size, weights_root=str(args.root/"weights"))
    (output/"config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    commands = [
        ["train_text.py", "--data", str(output/"train.json"), "--config", str(output/"config.yaml")],
        ["predict_text.py", "--data", str(output/"val.json"), "--config", str(output/"config.yaml"),
         "--checkpoint", str(output/"adapter"),"--checkpoint-choice","last", "--output", str(output/"predictions.json")],
        ["score_pipeline.py", "--truth", str(output/"val.json"), "--predictions", str(output/"predictions.json"),
         "--config", str(repo/"configs/scoring_placeholder.yaml"), "--output", str(output/"placeholder-score.json")],
    ]
    start = time.perf_counter()
    for command in commands:
        subprocess.run([sys.executable, str(repo/"scripts"/command[0]), *command[1:]], check=True)
    predicted = samples_from_json((output/"predictions.json").read_text(encoding="utf-8"))
    if sum(len(s.instances) for s in predicted) != sum(len(s.instances) for s in validation):
        raise AssertionError("Description branch changed instance count")
    if not all(i.text and i.text.strip() for s in predicted for i in s.instances):
        raise AssertionError("Synthetic smoke returned an empty description")
    ledger = [json.loads(line) for line in (output/"ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    inference = json.loads(ledger[-1]["notes"])["report"]
    report = dict(output=str(output), seconds=time.perf_counter()-start, inference=inference,
                  training=json.loads((output/"adapter/training-report.json").read_text()),
                  placeholder_score=json.loads((output/"placeholder-score.json").read_text())["overall"])
    (output/"smoke-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SMOKE", json.dumps(report))

if __name__ == "__main__":
    main()
