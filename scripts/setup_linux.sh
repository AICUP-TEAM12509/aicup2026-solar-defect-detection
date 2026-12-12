#!/usr/bin/env bash
# Pure pip in a new task-owned venv. No sudo, conda, system or existing env edits.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${AICUP_DATA_ROOT:?Set an explicit data root (WSL: /mnt/d/aicup-solar)}"
data_root=$(realpath -m -- "$AICUP_DATA_ROOT")
[[ "$data_root" != / ]] || { echo 'Refusing filesystem root'; exit 2; }
profile=${AICUP_PROFILE:-linux}
case "$profile" in
    linux) minor=3.11; torch_version=2.15.0+cu132; vision_version=0.29.2+cu132; cuda_tag=cu132
        requirement_stem=requirements-linux; constraints=cuda-constraints.txt; marker=.aicup-solar-wp2-owned ;;
    colab) minor=3.13; torch_version=2.14.1+cu130; vision_version=0.29.1+cu130; cuda_tag=cu130
        requirement_stem=requirements-colab; constraints=colab-constraints.txt; marker=.aicup-solar-wp3-colab-owned ;;
    *) echo "Unknown AICUP_PROFILE: $profile"; exit 2 ;;
esac
default_env=linux-wp2
if [[ "$profile" == colab ]]; then default_env=colab-wp3; fi
venv_dir=$(realpath -m -- "${AICUP_VENV_DIR:-$data_root/venvs/$default_env}")
[[ "$venv_dir" == "$data_root"/venvs/* ]] || { echo 'Venv must be under the task data root /venvs/'; exit 2; }
python_bin=${PYTHON_BIN:-python$minor}
"$python_bin" -c 'import sys; assert f"{sys.version_info.major}.{sys.version_info.minor}" == sys.argv[1], "Wrong Python for selected profile"' "$minor"
export PYTHONNOUSERSITE=1
export AICUP_DATA_ROOT="$data_root"
export PIP_CACHE_DIR="$data_root/cache/linux/pip"
export HF_HOME="$data_root/cache/linux/huggingface"
export TORCH_HOME="$data_root/cache/linux/torch"
export YOLO_CONFIG_DIR="$data_root/cache/linux/ultralytics"
export MPLCONFIGDIR="$data_root/cache/linux/matplotlib"
export MPLBACKEND=Agg
export CUDA_CACHE_PATH="$data_root/cache/linux/cuda"
export TRITON_CACHE_DIR="$data_root/cache/linux/triton"
export PYTORCH_KERNEL_CACHE_PATH="$data_root/cache/linux/torch-kernels"
export TORCHINDUCTOR_CACHE_DIR="$data_root/cache/linux/inductor"
export TMPDIR="$data_root/tmp/linux"
export NO_ALBUMENTATIONS_UPDATE=1
export SAM2_BUILD_CUDA=0
mkdir -p -- "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$TMPDIR" "$data_root/logs" \
    "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR"
if [[ -e "$venv_dir" ]]; then
    [[ "${AICUP_RESUME:-0}" == 1 && -f "$venv_dir/$marker" ]] || {
        echo 'Refusing existing venv; only explicit resume of a task-owned venv is allowed'; exit 2;
    }
else
    "$python_bin" -m venv --copies "$venv_dir"
    touch "$venv_dir/$marker"
fi
py="$venv_dir/bin/python"
requirements=${AICUP_REQUIREMENTS:-$repo/requirements/$requirement_stem.lock.txt}
[[ -f "$requirements" ]] || requirements="$repo/requirements/$requirement_stem.txt"
"$py" -m pip install --disable-pip-version-check 'pip==26.2.2' 'setuptools==84.2.1' 'wheel==0.48.0'
"$py" -m pip install --index-url "https://download.pytorch.org/whl/$cuda_tag" \
    "torch==$torch_version" "torchvision==$vision_version"
# SAM source build sees the already installed CUDA torch; its optional extension
# is intentionally disabled so no system CUDA toolkit/compiler is required.
"$py" -m pip install --no-build-isolation -c "$repo/configs/$constraints" -r "$requirements"
"$py" -m pip check
"$py" -m pip freeze > "$data_root/logs/$requirement_stem.actual.txt"
cat > "$venv_dir/activate-project.sh" <<EOF
source "$venv_dir/bin/activate"
export PYTHONNOUSERSITE=1 AICUP_DATA_ROOT="$data_root"
export PIP_CACHE_DIR="$PIP_CACHE_DIR" HF_HOME="$HF_HOME" TORCH_HOME="$TORCH_HOME"
export YOLO_CONFIG_DIR="$YOLO_CONFIG_DIR" MPLCONFIGDIR="$MPLCONFIGDIR" TMPDIR="$TMPDIR"
export MPLBACKEND=Agg CUDA_CACHE_PATH="$CUDA_CACHE_PATH" TRITON_CACHE_DIR="$TRITON_CACHE_DIR"
export PYTORCH_KERNEL_CACHE_PATH="$PYTORCH_KERNEL_CACHE_PATH" TORCHINDUCTOR_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR"
export PYTHONPATH="$repo/src"
export NO_ALBUMENTATIONS_UPDATE=1 SAM2_BUILD_CUDA=0
EOF
cd -- "$repo"
"$py" - <<'PY'
import os
from pathlib import Path
from ultralytics import settings
root = Path(os.environ["AICUP_DATA_ROOT"])
settings.update({"datasets_dir": str(root / "data"), "weights_dir": str(root / "weights"), "runs_dir": str(root / "runs")})
PY
"$py" scripts/check_env.py
"$py" -m pytest -q
