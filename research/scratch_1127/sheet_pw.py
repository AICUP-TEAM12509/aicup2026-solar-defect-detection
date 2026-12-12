import json, random
from pathlib import Path
import numpy as np, cv2
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
a, b = (json.loads((S / f"{n}.json").read_text(encoding="utf-8")) for n in ("g8p", "g8pw"))
D = [(k, i) for k in a for i, (x, y) in enumerate(zip(a[k], b[k])) if x["label"] != y["label"]]
random.seed(0); pick = random.sample(D, 24); tiles = []
for k, i in pick:
    img = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    p = np.round(np.array(a[k][i]["points"])).astype(np.int32); x0, y0 = p.min(0) - 40; x1, y1 = p.max(0) + 40
    x0, y0 = max(x0, 0), max(y0, 0); c = img.copy(); cv2.polylines(c, [p], True, (0, 255, 0), 1)
    for j, o in enumerate(a[k]):
        if o["label"] == "hotspot" and j != i: cv2.polylines(c, [np.round(np.array(o["points"])).astype(np.int32)], True, (255, 255, 0), 1)
    t = cv2.resize(c[y0:y1, x0:x1], (240, 200), interpolation=cv2.INTER_NEAREST); cv2.putText(t, Path(k).stem[5:] + f":{i}", (3, 14), 0, .45, (0, 255, 0), 1); tiles.append(t)
rows = [np.hstack(tiles[r * 6:(r + 1) * 6]) for r in range(4)]
cv2.imwrite("sheet_pw.png", np.vstack(rows)); print(len(D))
