"""Preserve small measured JSON evidence in git and print a reviewable table."""
import argparse
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar"))
    parser.add_argument("--experiment", choices=["wp2", "wp3"], default="wp2")
    args = parser.parse_args()
    directory = args.root / f"runs/{args.experiment}-vlm"
    reports = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json"))}
    sizes = ("2B", "4B-NF4", "8B-NF4") if args.experiment == "wp2" else ("4B", "4B-NF4", "8B", "8B-NF4")
    expected = [f"{size}-{side}-full.json" for size in sizes for side in (224, 448, 896)]
    missing = [name for name in expected if name not in reports]
    if missing:
        raise RuntimeError(f"Still missing measurements: {missing}")
    destination = Path(__file__).resolve().parents[1] / f"collaboration/evidence/{args.experiment}-vlm.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print("| Model | Side/image | Load s | Warm 1img / 2img s | Inference peaks MiB (1/2img) | Training peak MiB | Mean microstep s |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in expected:
        r = reports[name]
        inference = r.get("inference", [])
        times = "/".join(f"{v['seconds']:.4f}" for v in inference)
        peaks = "/".join(f"{v['peak']['allocated_mib']:.1f}" for v in inference)
        training = r.get("training_peak", {})
        microsteps = r.get("microsteps", [])
        duration = f"{statistics.mean(v['seconds'] for v in microsteps):.4f}" if microsteps else "-"
        label = r["model"].split("/")[1].replace("Qwen3-VL-", "")
        train_peak = f"{training['allocated_mib']:.1f}" if training else r["status"]
        print(f"| {label} | {r['side']} | {r.get('load_seconds', 0):.4f} | {times} | {peaks} | {train_peak} | {duration} |")
    print("\nBoundaries:")
    for name, r in reports.items():
        if name.endswith("boundary.json"):
            print(name, r["largest_pass_side"], r["smallest_fail_side"])
    print("Evidence:", destination)


if __name__ == "__main__":
    main()
