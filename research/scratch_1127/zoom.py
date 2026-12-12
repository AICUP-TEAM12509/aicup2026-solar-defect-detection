import json, sys, cv2, numpy as np
from pathlib import Path
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
sub = json.load(open("submissions/a15.json", encoding="utf-8"))
rows = {(r[0], r[1]): r for r in json.load(open(sys.argv[1] + "/col/cnnrows.json"))}
name, x0, y0, x1, y1, f = sys.argv[2], *map(int, sys.argv[3:8])
k = f"test/IR/image/{name}.jpg"
v = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
crop = cv2.resize(v[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
for j, o in enumerate(sub[k]):
    p = (np.asarray(o["points"]) - [x0, y0]) * f
    if o["label"] == "hotspot":
        cv2.polylines(crop, [np.round(p).astype(np.int32)], True, (0, 255, 0), 2)
    c = p.mean(0)
    if 0 < c[0] < crop.shape[1] and 0 < c[1] < crop.shape[0]:
        cv2.putText(crop, f"{rows[(k, j)][4]:.0f}", (int(c[0]) - 10, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 0), 1)
cv2.imwrite(sys.argv[1] + f"/col/{name}_z.png", crop)
