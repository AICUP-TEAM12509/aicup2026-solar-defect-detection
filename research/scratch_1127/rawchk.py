"""Does the DJI APP3 payload decode to a 640x512 uint16 field aligned with the visible ironbow JPEG?"""
import struct, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp37_warm_module import temperature_index
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
def raw(b):
    i, out = 2, []
    while i < len(b) - 4 and b[i] == 0xFF:
        m = b[i + 1]
        if m == 0xDA: break
        L = struct.unpack(">H", b[i + 2:i + 4])[0]
        if m == 0xE3: out.append(b[i + 4:i + 2 + L])
        i += 2 + L
    a = b"".join(out); return np.frombuffer(a, "<u2").reshape(512, 640) if len(a) == 655360 else None
fs = sorted(Path("D:/aicup-solar/external/pvhsd2025/x/train/images").glob("*.JPG"))[::400]
for f in fs[:12]:
    b = f.read_bytes(); R = raw(b).astype(np.float32); bgr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    T = temperature_index(bgr, curve).astype(np.float32)
    if T.shape != R.shape: T = cv2.resize(T, R.shape[::-1])
    c = np.corrcoef(R.ravel(), T.ravel())[0, 1]; sat = np.mean(T >= .98 * np.percentile(T, 99.9))
    print(f.name, bgr.shape, "raw p1/p50/p99.9", np.percentile(R, [1, 50, 99.9]).round(0), "corr raw~T", round(c, 3), "| T sat share", round(sat, 4), "| raw>=p99.9-2%span share", round(np.mean(R >= np.percentile(R, 99.9) - .02 * (np.percentile(R, 99.9) - np.percentile(R, 1))), 4))
