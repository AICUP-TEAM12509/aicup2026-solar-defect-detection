import sys, json
from pathlib import Path
import numpy as np, cv2
def dh(f):
    g = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE)
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.packbits((s[:, 1:] > s[:, :-1]).ravel())
tr = [Path(l.strip()) for l in open('D:/aicup-solar/runs/wp25/train.txt') if l.strip()]
va = [Path(l.strip()) for l in open('D:/aicup-solar/runs/wp25/val.txt') if l.strip()]
T = np.stack([dh(f) for f in tr]); V = np.stack([dh(f) for f in va])
tb = np.unpackbits(T, axis=1).astype(np.uint8); vb = np.unpackbits(V, axis=1).astype(np.uint8)
dist = (vb[:, None, :] != tb[None, :, :]).sum(2).min(1)
np.save(sys.argv[1], dist)
print(json.dumps({f'<= {t}': int((dist <= t).sum()) for t in (5, 10, 20, 30, 40)}), 'median', float(np.median(dist)))
