"""Record actual runtime versions; a published image manifest is not a live VM."""
import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import check_env  # Configure task-scoped native caches before any CUDA import.


def inspect():
    result = dict(queried_at=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                  executable=sys.executable, prefix=sys.prefix, platform=platform.platform(),
                  colab_release_tag=os.environ.get("COLAB_RELEASE_TAG"), packages={})
    for name in ("torch", "torchvision", "transformers", "peft", "bitsandbytes", "numpy"):
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    for label, command in (("nvidia_smi", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
                           ("nvcc", ["nvcc", "--version"])):
        if shutil.which(command[0]):
            proc = subprocess.run(command, capture_output=True, text=True, timeout=30)
            result[label] = dict(returncode=proc.returncode, stdout=proc.stdout.strip(), stderr=proc.stderr.strip())
        else:
            result[label] = None
    if result["packages"]["torch"]:
        import torch
        result.update(torch_cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            result.update(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                          compiled_architectures=torch.cuda.get_arch_list(),
                          bf16_supported=torch.cuda.is_bf16_supported(),
                          bf16_native_supported=torch.cuda.is_bf16_supported(including_emulation=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    content = json.dumps(inspect(), indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
