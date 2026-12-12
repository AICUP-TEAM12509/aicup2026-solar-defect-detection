"""Standard camera AGC modes applied to the FULL PV-HSD raw frame (before any masking), then module-pixel palette stats.
No test statistics are used to set anything here; the test row is printed only for comparison."""
import sys
from pathlib import Path
import numpy as np, cv2
sys.path.append(str(Path(__file__).resolve().parent))
from pv_render import raw_field
def he(raw, plateau):          # plateau histogram equalisation over the full frame (FLIR/DJI-style AGC)
    lo, hi = raw.min(), raw.max(); nb = 1024
    h, e = np.histogram(raw, nb, (lo, hi + 1)); h = np.minimum(h, plateau * h.mean()) if plateau else h
    c = np.cumsum(h).astype(np.float64); c = (c - c[0]) / max(c[-1] - c[0], 1)
    return np.interp(raw, (e[:-1] + e[1:]) / 2, c)
def lin(raw, a, b):
    lo, hi = np.percentile(raw, [a, b]); return np.clip((raw - lo) / max(hi - lo, 1), 0, 1)
def st(v):
    p = np.percentile(v, [1, 5, 50, 95, 99]); return [*p, np.mean(v >= .97)]
M = {"lin p0-100": lambda r: lin(r, 0, 100), "lin p1-99": lambda r: lin(r, 1, 99), "HE full": lambda r: he(r, 0), "HE plateau 5": lambda r: he(r, 5), "HE plateau 2": lambda r: he(r, 2)}
rows = {m: [] for m in M}
for f in sorted(Path("D:/aicup-solar/external/pvhsd2025_masked/valid/images").glob("*.JPG"))[::7][:200]:
    fg = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR).max(2) > 10
    src = Path("D:/aicup-solar/external/pvhsd2025/x/valid/images") / f.name
    if not src.exists() or fg.mean() < .02: continue
    raw = raw_field(src.read_bytes())
    if raw is None or raw.shape != fg.shape: continue
    for m, fn in M.items(): rows[m].append(st(fn(raw)[fg]))
print(f"{'mode':14s}  p1    p5    p50   p95   p99  | >=.97   (n frames)")
print(f"{'TEST colour':14s}  0.20  0.31  0.68  0.96  0.98 | 0.029")
for m, r in rows.items():
    A = np.median(np.array(r), 0); print(f"{m:14s} " + " ".join(f"{x:5.2f}" for x in A[:5]) + f" | {A[5]:.3f}   ({len(r)})")
