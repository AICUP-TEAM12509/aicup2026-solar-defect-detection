import json, sys, cv2, numpy as np
from pathlib import Path
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
sub = json.load(open(sys.argv[1], encoding="utf-8"))
for name in sys.argv[3:]:
    k = f"test/IR/image/{name}.jpg"
    v = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    big = cv2.resize(v, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    raw = big.copy()
    for o in sub[k]:
        if o["label"] == "hotspot":
            cv2.polylines(big, [np.round(np.asarray(o["points"]) * 2).astype(np.int32)], True, (0, 255, 0), 2)
    cv2.imwrite(str(Path(sys.argv[2]) / f"{name}_hot.png"), np.hstack([raw, big]) if False else big)
    cv2.imwrite(str(Path(sys.argv[2]) / f"{name}_raw.png"), raw)
