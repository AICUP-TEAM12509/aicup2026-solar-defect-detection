import json, sys
from pathlib import Path
import numpy as np, cv2
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, a15, x1, x2, gw = L("gq"), L("a15"), L("x1"), L("x2"), L("gw")
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
ks = sys.argv[2:]; tiles = []
for k in ks:
    im = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR); big = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for i, o in enumerate(gq[k]):
        p = np.round(np.asarray(o["points"]) * 2).astype(np.int32)
        if o["label"] == "hotspot": c = (0, 255, 0) if (gw[k][i]["label"] == "hotspot" and a15[k][i]["label"] != "hotspot") else (255, 255, 255)
        elif x1[k][i]["label"] == "hotspot" and a15[k][i]["label"] != "hotspot": c = (0, 255, 255)
        elif x2[k][i]["label"] == "hotspot" and a15[k][i]["label"] != "hotspot": c = (255, 0, 0)
        else: continue
        cv2.polylines(big, [p], True, c, 2)
    cv2.putText(big, k.split("/")[-1], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    tiles.append(big)
cv2.imwrite(sys.argv[1], np.vstack(tiles) if len(tiles) > 1 else tiles[0])
