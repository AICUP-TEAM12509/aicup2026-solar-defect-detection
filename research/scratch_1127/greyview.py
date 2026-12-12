import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
gq = json.loads((R / "submissions/gq.json").read_text(encoding="utf-8"))
pal = set(json.load(open("palz.json", encoding="utf-8")))
ks = sorted(k for k in gq if "/IR/" in k and k not in pal)
rng = np.random.default_rng(int(sys.argv[2])); pick = rng.choice(len(ks), 6, replace=False)
tiles = []
for j in pick:
    k = ks[j]; im = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    for o in gq[k]:
        if o["label"] == "hotspot": cv2.polylines(im, [np.round(np.asarray(o["points"])).astype(np.int32)], True, (0, 0, 255), 2)
    im = cv2.resize(im, (640, 512)); cv2.putText(im, Path(k).stem, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2); tiles.append(im)
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])]))
