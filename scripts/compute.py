"""JSON CLI for the local mock or future remote compute gateway."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aicup_solar.compute import load_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/compute/mock.json")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("submit").add_argument("spec", type=Path)
    for action in ("status", "cancel", "result"):
        commands.add_parser(action).add_argument("job_id")
    args = parser.parse_args()
    try:
        backend = load_backend(args.config)
        value = json.loads(args.spec.read_text(encoding="utf-8")) if args.action == "submit" else args.job_id
        print(json.dumps(getattr(backend, args.action)(value), ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
