#!/bin/bash
set -e
PY=/mnt/data/aicup-runtime/venv-ubuntu22-cu128/bin/python
echo "=== [1/3] Track 2 EO (yolo26m-seg @ 1024, 30 ep) ==="
$PY -u /mnt/data/gemma4-hotspot/train_track2_seg.py --task eo --epochs 30
echo "=== [2/3] Track 2 IR (yolo26l-seg @ 800, 25 ep) ==="
$PY -u /mnt/data/gemma4-hotspot/train_track2_seg.py --task ir --epochs 25
echo "=== [3/3] Track 2 Full TIoU Eval + Test vs gdl_del195 ==="
$PY -u /mnt/data/gemma4-hotspot/train_track2_seg.py --task eval_all
echo "=== TRACK 2 COMPLETE ==="
