"""Import dependencies and execute real CUDA kernels without downloading models."""

import importlib
import importlib.metadata
import os
import platform
import sys
from pathlib import Path

# Honor the task data root; unconfigured Linux uses an ignored local cache.
task_root = Path(os.environ.get("AICUP_DATA_ROOT", "D:/aicup-solar" if os.name == "nt"
                                else str(Path(__file__).resolve().parents[1] / ".cache/linux-data")))
library_cache = task_root / "cache"
if os.name != "nt":
    library_cache /= "linux"
os.environ.setdefault("HF_HOME", str(library_cache / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(library_cache / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(library_cache / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(library_cache / "matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
native_cache = task_root / "cache" / ("windows" if os.name == "nt" else "linux")
for variable, folder in {"CUDA_CACHE_PATH": "cuda", "TRITON_CACHE_DIR": "triton",
                         "PYTORCH_KERNEL_CACHE_PATH": "torch-kernels",
                         "TORCHINDUCTOR_CACHE_DIR": "inductor"}.items():
    cache_path = Path(os.environ.setdefault(variable, str(native_cache / folder)))
    cache_path.mkdir(parents=True, exist_ok=True)

PACKAGES = {
    "torch": "torch", "torchvision": "torchvision", "ultralytics": "ultralytics",
    "transformers": "transformers", "accelerate": "accelerate", "peft": "peft",
    "bert-score": "bert_score", "sentencepiece": "sentencepiece",
    "opencv-python": "cv2", "shapely": "shapely", "pycocotools": "pycocotools.mask",
    "albumentations": "albumentations", "scikit-learn": "sklearn", "pandas": "pandas",
    "numpy": "numpy", "tqdm": "tqdm", "pyyaml": "yaml",
    "matplotlib": "matplotlib", "pytest": "pytest",
    "sam-2": "sam2", "hydra-core": "hydra", "iopath": "iopath",
    "portalocker": "portalocker",
    "bitsandbytes": "bitsandbytes",
}

# Official headless Ultralytics supplies the same module on Linux servers.
DISTRIBUTION_ALIASES = {
    "ultralytics": ("ultralytics", "ultralytics-opencv-headless"),
    "opencv-python": ("opencv-python", "opencv-python-headless"),
}


def main():
    print(f"Python: {platform.python_version()}")
    print(f"Executable: {sys.executable}")
    for distribution, module in PACKAGES.items():
        importlib.import_module(module)
        for installed_name in DISTRIBUTION_ALIASES.get(distribution, (distribution,)):
            try:
                dist = importlib.metadata.distribution(installed_name)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        else:
            raise importlib.metadata.PackageNotFoundError(distribution)
        location = Path(dist.locate_file("")).resolve()
        if not location.is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError(f"Dependency outside environment: {distribution}: {location}")
        print(f"{installed_name}: {dist.version}")

    import torch

    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is not accepted")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute capability: {torch.cuda.get_device_capability(0)}")
    print(f"Compiled CUDA architectures: {torch.cuda.get_arch_list()}")
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
    x = torch.randn(2, 3, 32, 32, device="cuda", requires_grad=True)
    for label, mixed in (("FP32", False), ("autocast FP16", True)):
        conv.zero_grad(set_to_none=True)
        x.grad = None
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=mixed):
            y = conv(x)
            loss = y.float().square().mean()
        loss.backward()
        torch.cuda.synchronize()
        expected_dtype = torch.float16 if mixed else torch.float32
        assert y.is_cuda and y.dtype == expected_dtype
        for tensor in (y, loss, x.grad, conv.weight.grad, conv.bias.grad):
            assert tensor is not None and tensor.is_cuda and torch.isfinite(tensor).all()
        assert conv.weight.grad.abs().sum() > 0
        print(f"{label}: CUDA forward/backward PASS; output={tuple(y.shape)}; dtype={y.dtype}; finite nonzero weight gradients")
    print("Environment check: PASS")


if __name__ == "__main__":
    main()
