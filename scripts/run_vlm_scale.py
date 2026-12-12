"""Sequential isolated GPU measurements and a 32px LoRA feasibility boundary."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["2B", "4B", "8B", "4B-NF4", "8B-NF4"], required=True)
    parser.add_argument("--sparse-loss", action="store_true")
    parser.add_argument("--reuse-baselines", action="store_true", help="Only reuse known current-script 224/448/896 reports")
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar"))
    args = parser.parse_args()
    experiment = "wp3" if args.sparse_loss else "wp2"
    repo = Path(__file__).resolve().parents[1]
    logs = repo / ".codex-logs"
    logs.mkdir(exist_ok=True)
    results = []
    def run(side, train_only=False):
        command = [sys.executable, str(repo / "scripts/benchmark_vlm.py"), "--size", args.size,
                   "--side", str(side), "--root", str(args.root)]
        if train_only:
            command.append("--train-only")
        if args.sparse_loss:
            command.append("--sparse-loss")
        mode = "train" if train_only else "full"
        with (logs / f"{experiment}-b-{args.size}-{side}-{mode}.log").open("w", encoding="utf-8") as handle:
            result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
        report = json.loads((args.root / f"runs/{experiment}-vlm" / f"{args.size}-{side}-{mode}.json").read_text())
        results.append(dict(side=side, mode=mode, status=report["status"], stage=report.get("stage")))
        print(args.size, side, mode, report["status"], flush=True)
        if result.returncode not in (0, 2):
            raise RuntimeError(report.get("error", "Unexpected benchmark failure"))
        return report["status"] == "pass"

    low, high = 0, None
    # Measure both single- and two-image inference at >=3 input sizes, even if a
    # later training phase OOMs. Any error remains in that configuration's report.
    for side in (224, 448, 896):
        if args.reuse_baselines:
            report = json.loads((args.root / f"runs/{experiment}-vlm" / f"{args.size}-{side}-full.json").read_text())
            results.append(dict(side=side, mode="full", status=report["status"], reused=True))
            passed = report["status"] == "pass"
        else:
            passed = run(side)
        if passed:
            low = max(low, side)
        elif high is None:
            high = side
    if high is None:
        for side in (1280, 1792, 2240, 2816, 3584, 4096):
            if run(side, True):
                low = side
            else:
                high = side
                break
    if high is not None and low:
        while high-low > 32:
            middle = ((low+high)//64)*32
            if run(middle, True):
                low = middle
            else:
                high = middle
    summary = dict(size=args.size, largest_pass_side=low, smallest_fail_side=high,
                   interpretation="32px search under reported physical allocator budget; not a universal 16GB limit",
                   configurations=results)
    path = args.root / f"runs/{experiment}-vlm" / f"{args.size}-boundary.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
