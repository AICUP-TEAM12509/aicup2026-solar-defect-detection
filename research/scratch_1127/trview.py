import json, sys
from pathlib import Path
import numpy as np, cv2
TR = Path(r"D:\aicup-solar\data\9_16_train_set\extracted\9_16_train_set\train\IR")
tiles = []
for n in sys.argv[2:]:
    im = cv2.imdecode(np.fromfile(str(TR / "image" / f"{n}.jpg"), np.uint8), cv2.IMREAD_COLOR)
    if im is None: im = cv2.imdecode(np.fromfile(str(next((TR / "image").glob(n + ".*"))), np.uint8), cv2.IMREAD_COLOR)
    d = json.load(open(TR / "label" / f"{n}.json", encoding="utf-8"))
    im = cv2.resize(im, (640, 512))
    sx, sy = 640 / d.get("imageWidth", 640), 512 / d.get("imageHeight", 512)
    for s in d["shapes"]:
        if s["label"] != "solar_panel":
            p = np.round(np.asarray(s["points"]) * [sx, sy]).astype(np.int32); cv2.polylines(im, [p], True, (0, 0, 255), 2)
    cv2.putText(im, n, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2); tiles.append(im)
rows = [np.hstack(tiles[i:i + 2] + [np.zeros_like(tiles[0])] * (2 - len(tiles[i:i + 2]))) for i in range(0, len(tiles), 2)]
cv2.imwrite(sys.argv[1], np.vstack(rows))
