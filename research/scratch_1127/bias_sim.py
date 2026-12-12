"""Leave-one-group-out constant corner-bias correction on OOF.  For each held-out group, the 8 corner constants (per size
bin) are the mean (pred - GT) over the OTHER groups' matched pairs (crn_{mod}.npz); subtract them from every predicted
4-gon of that group, then score all three classes with the official TIoU (global sums)."""
import json, sys, collections
from pathlib import Path
import numpy as np, shapely, shapely.wkb
from shapely.geometry import Polygon
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from aicup_solar.official_scoring import class_image
from aicup_solar.official_data import polygon
from crn_data import order
BINS = [0, 25, 40, 80, 1e9]
def side(q): return float(np.sqrt(abs(Polygon(q).area)))
def sbin(L): return int(np.searchsorted(BINS, L, side="right") - 1)
cons = {}
for m in ("EO", "IR"):
    z = np.load(f"crn_{m}.npz"); P, G, grp = z["P"], z["G"], z["grp"]
    L = np.array([side(q) for q in P]); b = np.array([sbin(x) for x in L]); e = P - G
    for g in sorted(set(grp)):
        for k in range(4):
            sel = (grp != g) & (b == k)
            cons[(m, g, k)] = e[sel].mean(0) if sel.sum() > 50 else np.zeros((4, 2))
    allc = {k: e[b == k].mean(0) if (b == k).sum() > 50 else np.zeros((4, 2)) for k in range(4)}
    np.save(f"bias_{m}.npy", np.array([allc[k] for k in range(4)]))
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
O = lambda p: type("O", (), {"polygon": p})()
acc = collections.defaultdict(lambda: collections.defaultdict(float))
for s in d:
    m, g = s["metadata"]["modality"], s["group_id"]
    shp = json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"]
    pr = [(shapely.wkb.loads(bytes.fromhex(o["wkb"])), o["label"]) for o in s["instances"]]
    fixed = []
    for p, lab in pr:
        c = np.array(p.exterior.coords)[:-1]
        if len(c) == 4:
            q = order(c); q2 = q - cons[(m, g, sbin(side(q)))]; p2 = Polygon(q2)
            fixed.append((p2 if p2.is_valid and p2.area > 0 else p, lab))
        else: fixed.append((p, lab))
    for cls in ("solar_panel", "hotspot", "crack"):
        gt = [O(polygon(x["points"])) for x in shp if x["label"] == cls]
        for tag, pl in (("base", pr), ("fix", fixed)):
            pp = [O(p) for p, lab in pl if lab == cls]
            if not gt and not pp: continue
            a = acc[(m, cls, tag)]; a["G"] += len(gt); a["P"] += len(pp)
            if gt and pp:
                r = class_image(gt, pp); a["R"] += r["recall"].sum(); a["S"] += r["precision"].sum()
def f1(a):
    if a["G"] == 0 or a["P"] == 0: return 0.
    R_, P_ = a["R"] / a["G"], a["S"] / a["P"]; return 2 * R_ * P_ / (R_ + P_) if R_ + P_ else 0.
for m in ("EO", "IR"):
    for cls in ("solar_panel", "hotspot", "crack"):
        b, f = acc[(m, cls, "base")], acc[(m, cls, "fix")]
        if b["G"] or b["P"]: print(f"{m} {cls:11s} G {int(b['G']):6d} P {int(b['P']):6d} | F1 base {f1(b):.4f} -> fixed {f1(f):.4f} ({f1(f) - f1(b):+.4f})")
