import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "scripts"))
from wp37_warm_module import temperature_index
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
gq = json.loads((R / "submissions/gq.json").read_text(encoding="utf-8"))
keys = sorted(json.load(open("palz.json", encoding="utf-8")))
out = {}
for k in keys:
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    T = temperature_index(bgr, curve)
    fmax = int(T.max()); fr = []
    for o in gq[k]:
        m = np.zeros(T.shape, np.uint8); cv2.fillPoly(m, [np.round(np.asarray(o["points"])).astype(np.int32)], 1)
        v = T[m.astype(bool)]
        fr.append([int((v >= 255).sum()), int((v >= 250).sum()), int((v >= 240).sum()), int(v.size)])
    out[k] = dict(fmax=fmax, m=fr, frame255=int((T >= 255).sum()))
json.dump(out, open("sat.json", "w"))
print("frame max hist", np.bincount([v["fmax"] for v in out.values()])[-6:], "frames", len(out))
