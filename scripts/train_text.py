"""Fit a representative-sentence baseline or official-source NF4 LoRA."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import yaml
from aicup_solar.schema import samples_from_json
from aicup_solar.text_pipeline import configured_scorer, fit_representatives
from aicup_solar.segmentation import _record

def grouping(spec):
    if spec == "label":
        return lambda sample, instance: instance.label
    if spec.startswith("metadata:"):
        field = spec.split(":", 1)[1]
        return lambda sample, instance: sample.metadata[field]
    raise ValueError("group_key must be label or metadata:FIELD")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--resume", type=Path, help="Trusted task-created checkpoint.pt")
    parser.add_argument("--stop-after-steps", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    samples = samples_from_json(args.data.read_text(encoding="utf-8"))
    output = Path(config["output"])
    if output.exists() and not args.resume:
        raise FileExistsError(f"Refusing existing text checkpoint: {output}")
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    try:
        if config["mode"] == "baseline":
            pool = fit_representatives(samples, configured_scorer(config["scorer"]), grouping(config["group_key"]))
            (output/"representatives.json").write_text(json.dumps([dict(key=k, text=v) for k, v in pool.items()], ensure_ascii=False), encoding="utf-8")
            report = dict(groups=len(pool))
        elif config["mode"] == "vlm":
            from aicup_solar.vlm import finetune
            validation = samples_from_json(args.validation.read_text(encoding="utf-8")) if args.validation else None
            report = finetune(samples, config["vlm"], output, validation=validation,
                              resume=args.resume, stop_after_steps=args.stop_after_steps)
        else:
            raise ValueError("mode must be baseline or vlm")
        (output/"run-config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        _record(config, Path(__file__).resolve().parents[1], "train_text", dict(status="success", output=str(output), report=report))
        print(json.dumps(report, indent=2))
    except Exception as exc:
        _record(config, Path(__file__).resolve().parents[1], "train_text", dict(status="failed", error=repr(exc)))
        raise

if __name__ == "__main__":
    main()
