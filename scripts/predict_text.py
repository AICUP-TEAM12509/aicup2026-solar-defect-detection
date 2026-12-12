"""Batch description generation to internal JSON, using predicted instances."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import yaml
from train_text import grouping
from aicup_solar.schema import samples_from_json, samples_to_json
from aicup_solar.text_pipeline import baseline_describe
from aicup_solar.segmentation import _record
from aicup_solar.provenance import artifacts, attach, config_sha,check_artifacts
from aicup_solar.checkpoints import resolve_checkpoint


def checkpoint_files(checkpoint, mode):
    """Only the files inference actually loads. Outputs are often written next to
    a checkpoint, so hashing the whole directory would invalidate itself."""
    checkpoint = Path(checkpoint)
    if mode == "baseline":
        names = ["representatives.json"]
    elif mode == "vlm":
        names = ["adapter_config.json", "adapter_model.safetensors", "training-config.json"]
    else:
        raise ValueError("mode must be baseline or vlm")
    missing = [n for n in names if not (checkpoint/n).is_file()]
    if missing:
        raise FileNotFoundError(f"Text checkpoint {checkpoint} lacks {missing}")
    return [checkpoint/n for n in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-choice",choices=['best','last'])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    samples = samples_from_json(args.data.read_text(encoding="utf-8"))
    try:
        requested=str(args.checkpoint)
        args.checkpoint=resolve_checkpoint(args.checkpoint,config['mode'],args.checkpoint_choice)
        source = dict(artifacts=artifacts(checkpoint_files(args.checkpoint, config["mode"])), config_sha256=config_sha(config))
        source['checkpoint_selection']=dict(requested=requested,choice=args.checkpoint_choice,resolved=str(args.checkpoint))
        if config['mode']=='vlm' and (Path(requested)/'checkpoint_index.json').is_file():
            source['artifacts']+=artifacts([Path(requested)/'checkpoint_index.json'])
        consensus=config.get('vlm',{}).get('consensus',{})
        if config['mode']=='vlm' and consensus.get('enabled') and consensus.get('include_representative'):
            source['artifacts']+=artifacts([consensus['representatives_path']])
        if config["mode"] == "baseline":
            pool = {r["key"]: r["text"] for r in json.loads((args.checkpoint/"representatives.json").read_text(encoding="utf-8"))}
            predictions = baseline_describe(samples, pool, grouping(config["group_key"]), missing=config.get("missing", "error"))
            report = dict(samples=len(samples))
        elif config["mode"] == "vlm":
            from aicup_solar.vlm import describe
            predictions, report = describe(samples, config["vlm"], args.checkpoint)
            source["base_model"] = report["source"]
        else:
            raise ValueError("mode must be baseline or vlm")
        predictions = attach(predictions, "text", source)
        check_artifacts(source['artifacts'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(samples_to_json(predictions), encoding="utf-8")
        _record(config, Path(__file__).resolve().parents[1], "predict_text", dict(status="success", output=str(args.output), report=report))
        print(json.dumps(report, indent=2))
    except Exception as exc:
        _record(config, Path(__file__).resolve().parents[1], "predict_text", dict(status="failed", error=repr(exc)))
        raise

if __name__ == "__main__":
    main()
