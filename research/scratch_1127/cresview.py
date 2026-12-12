import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
gq = json.loads((R / "submissions/gq.json").read_text(encoding="utf-8"))
C = json.load(open("cres.json")); cr = np.load("cres_mask.npy")
idx = [j for j in np.nonzero(cr)[0] if gq[C[j]["k"]][C[j]["i"]]["label"] != "hotspot"]
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0); pick = rng.choice(idx, 24, replace=False)
tiles = []
cache = {}
for j in pick:
    k, i = C[j]["k"], C[j]["i"]
    if k not in cache: cache[k] = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    im = cache[k].copy(); p = np.round(np.asarray(gq[k][i]["points"])).astype(np.int32)
    x0, y0 = p.min(0); x1, y1 = p.max(0); pad = 40
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad); x1, y1 = min(im.shape[1], x1 + pad), min(im.shape[0], y1 + pad)
    cv2.polylines(im, [p], True, (0, 255, 0), 1)
    t = cv2.resize(im[y0:y1, x0:x1], (240, 200)); cv2.putText(t, f"{Path(k).stem[5:]}:{i}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1); tiles.append(t)
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[r * 6:(r + 1) * 6]) for r in range(4)]))
