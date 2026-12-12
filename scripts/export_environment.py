"""Export the active environment, preserving a CUDA package index for rebuilds."""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conda", default="C:/Anaconda/Scripts/conda.exe")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (root / "requirements/requirements.lock.txt").write_text(frozen.rstrip() + "\n", encoding="utf-8")
    raw = subprocess.check_output([args.conda, "env", "export", "--prefix", sys.prefix], text=True)
    environment = yaml.safe_load(raw)
    environment.pop("prefix", None)
    for dependency in environment["dependencies"]:
        if isinstance(dependency, dict) and "pip" in dependency:
            # conda export loses PEP 610 VCS provenance (e.g. SAM-2==1.0).
            # pip freeze preserves the immutable source commit.
            direct = {}
            for line in frozen.splitlines():
                if " @ " in line:
                    name = line.split(" @ ", 1)[0].lower().replace("_", "-")
                    direct[name] = line
            dependency["pip"] = [
                direct.get(line.split("==", 1)[0].lower().replace("_", "-"), line)
                for line in dependency["pip"]
            ]
            dependency["pip"].insert(0, "--extra-index-url https://download.pytorch.org/whl/cu132")
    (root / "requirements/environment.yml").write_text(
        yaml.safe_dump(environment, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
