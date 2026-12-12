import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
import numpy as np
from wp56_build import render
from pv_render import raw_field
fp = Path([l.strip() for l in open("D:/aicup-solar/runs/wp25/train.txt", encoding="utf-8") if l.strip()][0]); raw = raw_field(fp.read_bytes())
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy"); rng = np.random.default_rng(0)
for _ in range(6): img, idx = render(raw, rng, curve); print(img.shape, img.dtype, idx.min(), idx.max(), round(float(np.median(idx)), 1))
