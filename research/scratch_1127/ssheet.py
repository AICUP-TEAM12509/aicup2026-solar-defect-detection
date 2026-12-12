import json, sys
from pathlib import Path
import numpy as np, cv2
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
SUB = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
a15 = json.loads((SUB / "a15.json").read_text(encoding="utf-8"))
f, out, start = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
R = [r for r in json.load(open("strip.json")) if not r["hot"] and r["uni"] >= .7]
top = sorted(R, key=lambda r: -r[f])[start:start + 32]
tiles = []
cache = {}
for r in top:
    if r["k"] not in cache: cache[r["k"]] = cv2.imdecode(np.fromfile(str(TEST / r["k"]), np.uint8), 1)
    im = cache[r["k"]].copy(); p = np.array(a15[r["k"]][r["i"]]["points"], np.int32)
    x, y, w, h = cv2.boundingRect(p); pad = 25
    cv2.polylines(im, [p], True, (0, 255, 0), 1)
    c = im[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    c = cv2.resize(c, (150, 170), interpolation=cv2.INTER_NEAREST)
    cv2.putText(c, f"{r['k'][-7:-4]}:{r['i']} {r[f]:.2f}", (2, 165), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
    tiles.append(c)
while len(tiles) % 8: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
