"""Per colour-frame module (a15 geometry): detector mean score (wp46 cache), peak short/long-axis position and peak
contrast on the palette temperature index. Groups match the LB-tested sets (a15 / a05 extras, edge / interior)."""
import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "scripts"))
from wp37_warm_module import temperature_index
from wp38_edge_peak import peak_position
TEST = Path(r"D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set")
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
det = json.load(open("D:/aicup-solar/runs/wp46/test-obj-det.json"))
L = lambda n: json.loads((R / "submissions" / f"{n}.json").read_text(encoding="utf-8"))
a15, a05 = L("a15"), L("a05")
rows = []
for k, sc in det.items():
    bgr = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    idx = temperature_index(bgr, curve)
    assert len(sc) == len(a15[k])
    for i, o in enumerate(a15[k]):
        pos = peak_position(idx, o["points"], contrast=True)
        rows.append(dict(k=k, i=i, s=float(sc[i]), a15=o["label"] == "hotspot", a05=a05[k][i]["label"] == "hotspot",
                         ly=None if pos is None else pos[0], sx=None if pos is None else pos[1], ct=None if pos is None else pos[2]))
json.dump(rows, open("edgefeat.json", "w"))
import collections
c = collections.Counter()
for r in rows:
    if r["sx"] is None: continue
    e = r["sx"] >= .75
    g = "a15" if r["a15"] else ("a05x" if r["a05"] else "none")
    c[(g, e)] += 1
print(c)
