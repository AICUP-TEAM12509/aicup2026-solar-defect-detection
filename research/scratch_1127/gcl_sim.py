"""Official-TIoU simulation of the CNN corner refiner (group-CV OOF predictions crn_{mod}_oofpred.npy).
Every matched predicted 4-gon gets its refined corners (alpha-scaled, canonical move clipped to `clip` px); unmatched
predictions keep the original geometry (at test they would also be refined, so this is slightly conservative)."""
import json, sys, collections
from pathlib import Path
import numpy as np, cv2, shapely.wkb
from shapely.geometry import Polygon
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from aicup_solar.official_scoring import class_image
from aicup_solar.official_data import polygon
from crn_data import order, CAN
mods = ["EO"]
CFG = [(1., 99), (.75, 99), (1., 2.), (.5, 99)]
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

ref = {}
for m in mods:
    z = np.load(f"crn_{m}.npz"); P, fr = z["P"], z["frame"]; off = np.load(f"crn_{m}_oofpred.npy").reshape(-1, 4, 2)
    for i in range(len(P)):
        H = np.linalg.inv(cv2.getPerspectiveTransform(P[i].astype(np.float32), CAN.astype(np.float32)))
        outs = []
        for a, clip in CFG:
            o = off[i] * a; n = np.linalg.norm(o, axis=1, keepdims=True); o = np.where(n > clip, o * clip / np.maximum(n, 1e-9), o)
            outs.append(cv2.perspectiveTransform((CAN + o)[None], H)[0])
        ref[(int(fr[i]), tuple(np.round(P[i], 2).ravel()))] = outs
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
O = lambda p: type("O", (), {"polygon": p})()
acc = collections.defaultdict(lambda: collections.defaultdict(float)); hit = collections.Counter()
for fi, s in enumerate(d):
    m = s["metadata"]["modality"]
    if m not in mods: continue
    shp = json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"]
    pr = [(shapely.wkb.loads(bytes.fromhex(o["wkb"])), o["label"]) for o in s["instances"]]
    var = {"base": pr}
    for c in range(len(CFG)):
        out = []
        for p, lab in pr:
            cc = np.array(p.exterior.coords)[:-1]
            if len(cc) == 4:
                key = (fi, tuple(np.round(order(cc).astype(np.float32), 2).ravel()))
                sd = side(order(cc)); qq = None
                if c == 0 and sd >= 25:
                    qq = order(cc) - cons[(m, s["group_id"], sbin(sd))] if (80 <= sd < 160 or sd >= 250 or key not in ref) else ref[key][0]
                elif c == 1 and sd >= 25:
                    qq = order(cc) - cons[(m, s["group_id"], sbin(sd))] if (80 <= sd < 160 or key not in ref) else ref[key][0]
                elif c == 2 and sd >= 25:
                    qq = order(cc) - cons[(m, s["group_id"], sbin(sd))]
                elif c in (0, 3) and key in ref:
                    qq = ref[key][c]
                if qq is not None:
                    q = Polygon(qq); hit[(m, c)] += 1
                    if q.is_valid and q.area > 0: out.append((q, lab)); continue
            out.append((p, lab))
        var[f"c{c}"] = out
    for cls in ("solar_panel", "hotspot", "crack"):
        gt = [O(polygon(x["points"])) for x in shp if x["label"] == cls]
        for tag, pl in var.items():
            pp = [O(p) for p, lab in pl if lab == cls]
            if not gt and not pp: continue
            a = acc[(m, cls, tag)]; a["G"] += len(gt); a["P"] += len(pp)
            if gt and pp:
                r = class_image(gt, pp); a["R"] += r["recall"].sum(); a["S"] += r["precision"].sum()
def f1(a):
    if a["G"] == 0 or a["P"] == 0: return 0.
    R_, P_ = a["R"] / a["G"], a["S"] / a["P"]; return 2 * R_ * P_ / (R_ + P_) if R_ + P_ else 0.
print("refined hits", dict(hit))
for m in mods:
    for cls in ("solar_panel", "hotspot", "crack"):
        b = acc[(m, cls, "base")]
        if not (b["G"] or b["P"]): continue
        print(m, cls, f"base {f1(b):.4f}", " ".join(f"{nm}: {f1(acc[(m, cls, f'c{c}')]):.5f} (R {acc[(m, cls, f'c{c}')]['R']/max(acc[(m, cls, f'c{c}')]['G'],1):.5f} P {acc[(m, cls, f'c{c}')]['S']/max(acc[(m, cls, f'c{c}')]['P'],1):.5f})" for c, nm in enumerate(["gcl", "gcb", "const", "cnn.75"])))
