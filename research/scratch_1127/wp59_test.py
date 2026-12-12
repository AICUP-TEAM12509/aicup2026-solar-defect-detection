"""WP59 features for every IR module of gdl (test).  Colour frames: palette index via the fixed test palette curve;
grey frames: grey level.  Writes wp59_test.json  [{k,i,colour,...features}]"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts"); sys.path.append(str(Path(__file__).resolve().parent))
from wp37_warm_module import temperature_index
from wp59_feat import frame_features
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
g = json.load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\gdl.json", encoding="utf-8"))
B = json.load(open("D:/aicup-solar/runs/wp12/test-blob-scores.json", encoding="utf-8"))
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
rows = []; t0 = time.time()
for n, k in enumerate(sorted(x for x in g if "/IR/" in x)):
    img = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    col = bool(B[k]["colour"]); fg = img.max(2) > 10
    T = temperature_index(img, curve).astype(np.float32) if col else img.astype(np.float32).mean(2)
    polys = [np.asarray(o["points"], np.float32) for o in g[k]]
    for i, f in enumerate(frame_features(T, fg, polys)):
        f.update(k=k, i=i, colour=col, hot=g[k][i]["label"] == "hotspot"); rows.append(f)
    if n % 100 == 0: print(n, len(rows), round(time.time() - t0), flush=True)
json.dump(rows, open("wp59_test.json", "w"))
print("done", len(rows))
