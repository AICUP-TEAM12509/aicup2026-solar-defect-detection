#!/bin/bash
set -e
PY=/mnt/data/aicup-runtime/venv-ubuntu22-cu128/bin/python
mkdir -p /tmp/pvhsd2025 /tmp/goal_work/torch_cache /tmp/goal_work/hf_cache
echo "=== [1/3] Unzipping PV-HSD-2025 to /tmp/pvhsd2025 ==="
$PY -m zipfile -e /tmp/PV-HSD-2025.zip /tmp/pvhsd2025
# Handle nested folder if zip has top-level dir
if [ ! -d /tmp/pvhsd2025/train ] && [ -d /tmp/pvhsd2025/PV-HSD-2025/train ]; then
  mv /tmp/pvhsd2025/PV-HSD-2025/* /tmp/pvhsd2025/
fi
echo "=== [2/3] Rebuilding /tmp/pvhsd2025_masked via seg_pvhsd_y26.py ==="
$PY -u /mnt/data/gemma4-hotspot/seg_pvhsd_y26.py
echo "=== [3/3] Training v12 Grid Neighbor-Aligned Residual (CAFormer-B36) ==="
$PY -u /mnt/data/gemma4-hotspot/train_v12_grid_residual.py
echo "=== ALL V12 DONE ==="
