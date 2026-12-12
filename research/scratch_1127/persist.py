"""Grey IR: is a hot module (blob z>=4) also hot in an overlapping view (WP49 link, projected centroid)?
Run on train (GT polygons, labels for calibration) and test (a15 polygons). Persistence should separate real thermal
anomalies from glare/reflections."""
import json, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts"); sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
from wp49_crack_views import RIG, module_at, TRAIN, TEST, link, project, read_grey
import aicup_solar.ir_blob as B
S = Path(__file__).parent; A = np.array(RIG)
cols = set(json.loads((S / "col/cols.json").read_text()))
def zs(path, polys):
    rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return B.module_scores(rgb, polys)["z"]
def analyse(name, frames):  # frames: key -> (path, polys, labels, eo_crack_per_ir_module or None)
    Z = {k: zs(p, P) for k, (p, P, _, _) in frames.items()}
    links = link({k: read_grey(p) for k, (p, _, _, _) in frames.items()})
    nb = Counter(); best = {}
    for ka, kb, H in links:
        P = frames[ka][1]; Q = frames[kb][1]
        for i, pp in enumerate(P):
            q = project(H, np.asarray(pp.centroid.coords[0]))
            j = module_at(Q, q) if (0 <= q[0] < 640 and 0 <= q[1] < 512) else None
            if j is not None:
                best[(ka, i)] = max(best.get((ka, i), -99), float(Z[kb][j])); nb[(ka, i)] += 1
    rows = []
    for k, (p, P, lab, ec) in frames.items():
        for i in range(len(P)):
            rows.append(dict(k=k, i=i, z=float(Z[k][i]), other=best.get((k, i)), nv=nb[(k, i)], lab=lab[i], ec=ec[i] if ec else None))
    json.dump(rows, open(S / f"persist_{name}.json", "w"))
    print(name, "frames", len(frames), "links", len(links), "modules with a linked view", sum(r["other"] is not None for r in rows))
    for zlo, zhi in [(4, 6), (6, 8), (8, 12), (12, 999)]:
        for per in ["persist(other>=3)", "transient(other<1.5)"]:
            s = [r for r in rows if zlo <= r["z"] < zhi and r["other"] is not None and ((r["other"] >= 3) if per.startswith("p") else (r["other"] < 1.5))]
            if not s: continue
            msg = f"  z[{zlo},{zhi}) {per:22s} n={len(s):4d}"
            if s[0]["lab"] is not None: msg += f" P(IR hot)={np.mean([r['lab']=='hotspot' for r in s]):.2f}"
            if s[0]["ec"] is not None: msg += f" P(EO crack)={np.mean([r['ec'] for r in s]):.2f}"
            print(msg)
# train
tr = {}
for f in sorted((TRAIN / "train/IR/label").glob("*.json")):
    ir = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    ef = TRAIN / "train/EO/label" / f.name
    eo = [s for s in json.loads(ef.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3] if ef.exists() else []
    ip = [Polygon(s["points"]).buffer(0) for s in ir]
    ec = [False] * len(ip)
    for s in eo:
        if s["label"] != "crack": continue
        c = Polygon(s["points"]).buffer(0).centroid.coords[0]; q = A @ [c[0], c[1], 1]; j = module_at(ip, q)
        if j is not None: ec[j] = True
    tr[f.stem] = (TRAIN / "train/IR/image" / (f.stem + ".jpg"), ip, [s["label"] for s in ir], ec)
analyse("train", tr)
a15 = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json").read_text(encoding="utf-8"))
te = {k: (TEST / k, [Polygon(o["points"]).buffer(0) for o in v], [None] * len(v), None) for k, v in a15.items() if "/IR/" in k and k not in cols}
analyse("test", te)
