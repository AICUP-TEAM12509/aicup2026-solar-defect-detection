"""GPT 11-25 round 3: how much of the panel TIoU loss is geometry?  OOF (wp7 oof-best) vs train GT.
Global sums as the official rule: R = sum r(g)/|G|, P = sum s(p)/|P|.  Oracle: replace each 1-to-1 matched (IoU>=.5)
predicted quad by its GT polygon."""
import json, sys, collections
from pathlib import Path
import numpy as np, shapely, shapely.wkb
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src"))
from aicup_solar.official_scoring import class_image
from aicup_solar.official_data import polygon
d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
C = "solar_panel"
acc = collections.defaultdict(lambda: collections.defaultdict(float))
ious = collections.defaultdict(list); sizes = collections.defaultdict(list)
for s in d:
    mod = s["metadata"]["modality"]
    gt = [polygon(sh["points"]) for sh in json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"] if sh["label"] == C]
    pr = [shapely.wkb.loads(bytes.fromhex(o["wkb"])) for o in s["instances"] if o["label"] == C]
    gd = [{"points": None}]
    g_obj = [type("O", (), {"polygon": p})() for p in gt]; p_obj = [type("O", (), {"polygon": p})() for p in pr]
    r = class_image(g_obj, p_obj)
    a = acc[mod]; a["G"] += len(gt); a["P"] += len(pr); a["R"] += r["recall"].sum(); a["S"] += r["precision"].sum()
    a["matched"] += len(r["matches"])
    for i, j in r["matches"]:
        ious[mod].append(r["iou"][i, j]); sizes[mod].append(np.sqrt(gt[i].area))
    # oracle: swap matched preds for their GT
    pr2 = list(pr)
    for i, j in r["matches"]: pr2[j] = gt[i]
    r2 = class_image(g_obj, [type("O", (), {"polygon": p})() for p in pr2])
    a["R2"] += r2["recall"].sum(); a["S2"] += r2["precision"].sum()
    # recall-oracle: also add missing GT (unmatched) as extra preds
    um = [gt[i] for i in range(len(gt)) if i not in {m[0] for m in r["matches"]}]
    r3 = class_image(g_obj, [type("O", (), {"polygon": p})() for p in pr2 + um])
    a["R3"] += r3["recall"].sum(); a["S3"] += r3["precision"].sum(); a["P3"] += len(pr2) + len(um)
f1 = lambda R_, P_: 2 * R_ * P_ / (R_ + P_)
for mod, a in acc.items():
    Rr, Pp = a["R"] / a["G"], a["S"] / a["P"]
    print(f"{mod}: G {int(a['G'])} P {int(a['P'])} matched {int(a['matched'])} | R {Rr:.4f} P {Pp:.4f} F1 {f1(Rr, Pp):.4f}"
          f" | geom-oracle F1 {f1(a['R2'] / a['G'], a['S2'] / a['P']):.4f} | +missing-GT F1 {f1(a['R3'] / a['G'], a['S3'] / a['P3']):.4f}")
    iu = np.array(ious[mod]); sz = np.array(sizes[mod])
    print(f"   matched IoU pct [10,25,50,75,90] {np.percentile(iu, [10, 25, 50, 75, 90]).round(3)} mean {iu.mean():.4f}"
          f" | sqrt-area pct {np.percentile(sz, [10, 50, 90]).round(1)} | IoU by size tercile {[round(float(iu[(sz >= lo) & (sz <= hi)].mean()), 4) for lo, hi in zip(np.percentile(sz, [0, 33.3, 66.7]), np.percentile(sz, [33.3, 66.7, 100]))]}")
