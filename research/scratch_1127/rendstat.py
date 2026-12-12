"""Rendering statistics of test colour IR vs PV-HSD (images only): palette-index distribution inside modules/foreground."""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp37_warm_module import temperature_index
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy"); NC = len(curve)
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
def st(T, fg):
    v = T[fg].astype(np.float32) / (NC - 1)
    p = np.percentile(v, [1, 5, 50, 95, 99, 99.9]); return [*p, np.mean(v >= .98 * p[-1]), np.mean(v >= .97), np.mean(v <= .03), p[3] - p[1]]
rows = {"test": [], "pvhsd": []}
for k in sorted(json.load(open("palz.json", encoding="utf-8"))):
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR); T = temperature_index(bgr, curve)
    rows["test"].append(st(T, bgr.max(2) > 10))
for f in sorted(Path(sys.argv[1]).rglob("*.[jJ][pP][gG]"))[::7][:200]:
    bgr = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR); T = temperature_index(bgr, curve)
    rows["pvhsd"].append(st(T, bgr.max(2) > 10))
print("palette entries", NC)
print(f"{'':6s} {'p1':>5s} {'p5':>5s} {'p50':>5s} {'p95':>5s} {'p99':>5s} {'p99.9':>5s} | {'sat98':>6s} {'>=.97':>6s} {'<=.03':>6s} {'p95-p5':>6s}")
for n, r in rows.items():
    A = np.array(r); print(f"{n:6s}", " ".join(f"{x:5.2f}" for x in np.median(A, 0)[:6]), "|", " ".join(f"{x:6.3f}" for x in np.median(A, 0)[6:]), f" (n {len(A)})")
