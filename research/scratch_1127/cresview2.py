import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
gq = json.loads((R / "submissions/gq.json").read_text(encoding="utf-8"))
C = json.load(open("cres.json"))
rule = eval("lambda r: " + sys.argv[2]); key = eval("lambda r: " + sys.argv[3])
idx = [j for j, r in enumerate(C) if "barea" in r and rule(r) and gq[r["k"]][r["i"]]["label"] != "hotspot"]
print("n", len(idx), "frames", len({C[j]["k"] for j in idx}))
idx = sorted(idx, key=lambda j: -key(C[j]))[int(sys.argv[4]):int(sys.argv[4]) + 24]
tiles = []; cache = {}
for j in idx:
    k, i = C[j]["k"], C[j]["i"]
    if k not in cache: cache[k] = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    im = cache[k].copy(); p = np.round(np.asarray(gq[k][i]["points"])).astype(np.int32)
    x0, y0 = p.min(0); x1, y1 = p.max(0); pad = 30
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad); x1, y1 = min(im.shape[1], x1 + pad), min(im.shape[0], y1 + pad)
    cv2.polylines(im, [p], True, (0, 255, 0), 1)
    t = cv2.resize(im[y0:y1, x0:x1], (200, 260), interpolation=cv2.INTER_NEAREST); cv2.putText(t, f"{Path(k).stem[5:]}:{i}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1); tiles.append(t)
while len(tiles) < 24: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[r * 8:(r + 1) * 8]) for r in range(3)]))
