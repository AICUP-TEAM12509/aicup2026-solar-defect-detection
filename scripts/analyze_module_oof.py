"""Class-agnostic score and size diagnostics; confidential inputs stay external."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from aicup_solar.schema import samples_from_json
from aicup_solar.official_scoring import evaluate, class_image
from module_split import fold_indices, agnostic


def main():
    p = argparse.ArgumentParser()
    p.add_argument("predictions", type=Path)
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--fold", type=int, default=2)
    p.add_argument("--modality", choices=["EO", "IR"], default="IR")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    samples = samples_from_json((a.root / "prepared/train.json").read_text(encoding="utf-8"))
    _, val = fold_indices(samples, a.fold)
    truth = [agnostic(samples[i]) for i in val if samples[i].metadata["modality"] == a.modality]
    guesses = {s.sample_id: agnostic(s) for s in samples_from_json(a.predictions.read_text(encoding="utf-8"))}
    pred = [guesses[s.sample_id] for s in truth]
    result = evaluate(truth, pred)["per_class"]["solar_panel"]
    groups = {"under300": [], "300to1500": [], "1500plus": []}
    for actual, guess in zip(truth, pred):
        iou = class_image(actual.instances, guess.instances)["iou"]
        best = iou.max(axis=1) if iou.shape[1] else np.zeros(len(actual.instances))
        for inst, value in zip(actual.instances, best):
            key = "under300" if inst.polygon.area < 300 else "300to1500" if inst.polygon.area < 1500 else "1500plus"
            groups[key].append(float(value))
    output = dict(modality=a.modality, fold=a.fold, images=len(truth), score=result,
                  size_bins={k: dict(gt=len(v), recall_iou50=float(np.mean(np.array(v) >= .5)), mean=float(np.mean(v)),
                                    quantiles=np.quantile(v, [0, .1, .5, .9, 1]).tolist()) if v else dict(gt=0) for k, v in groups.items()})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(output, indent=1), encoding="utf-8")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
