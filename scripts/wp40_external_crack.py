"""WP40: add external labelled EO damage crops (Roboflow 'Solar Panel Damage Detection', Public Domain) to the
crack classifier and test whether unseen crack groups (G01, G07) improve.

crops: Physical Damage boxes -> positive; Non Defective / Dusty / Bird Drop / Snow boxes -> negative (hard negatives).
Boxes are cropped, rotated to landscape and resized to the module crop size (192x320, RGB), features from frozen
DINOv2 (same as WP39). Probe: train on competition groups != held + all external crops, test on held group.
usage: python -I scripts/wp40_external_crack.py crops
       python -I scripts/wp40_external_crack.py probe --arch vitl14
"""
import argparse
import json
import sys
from pathlib import Path

EXT = Path("D:/aicup-solar/data/external/roboflow-spdd-v1")
OUT = Path("D:/aicup-solar/runs/wp40")
NEG = {"Non Defective", "Dusty", "Bird Drop", "Snow"}


def build_crops():
    import cv2
    import numpy as np
    xs, ys, srcs = [], [], []
    for sp in ["train", "valid", "test"]:
        d = json.loads((EXT / sp / "_annotations.coco.json").read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        imgs = {i["id"]: i["file_name"] for i in d["images"]}
        cache = {}
        for a in d["annotations"]:
            name = cats[a["category_id"]]
            if name != "Physical Damage" and name not in NEG:
                continue
            x, y, w, h = a["bbox"]
            if w < 12 or h < 12:
                continue
            f = imgs[a["image_id"]]
            if f not in cache:
                cache[f] = cv2.cvtColor(cv2.imdecode(np.fromfile(str(EXT / sp / f), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            im = cache[f]
            c = im[int(y):int(y + h), int(x):int(x + w)]
            if c.size == 0:
                continue
            if c.shape[0] > c.shape[1]:
                c = np.rot90(c)
            xs.append(cv2.resize(np.ascontiguousarray(c), (320, 192), interpolation=cv2.INTER_AREA))
            ys.append(int(name == "Physical Damage")); srcs.append(f"{sp}/{f}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "ext-crops.npz", x=np.stack(xs), y=np.array(ys), src=np.array(srcs))
    print(json.dumps(dict(n=len(ys), pos=int(sum(ys)))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["crops", "probe"])
    p.add_argument("--arch", default="vitl14")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.cmd == "crops":
        return build_crops()
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from wp39_dino_probe import load_backbone, features
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler
    ext = np.load(OUT / "ext-crops.npz")
    fe_path = OUT / f"ext-{a.arch}-feat.npy"
    if not fe_path.exists():
        np.save(fe_path, features(load_backbone(a.arch), ext["x"]).astype(np.float16))
    fe = np.load(fe_path).astype(np.float32); ye = ext["y"]
    z = np.load("D:/aicup-solar/runs/wp7/cls/EO-hr-gt-crops.npz")
    f = np.load(f"D:/aicup-solar/runs/wp39/EO-{a.arch}-gt-feat.npy").astype(np.float32)
    y = (z["texts"] != "").astype(int); g = z["groups"]
    oof = np.load("D:/aicup-solar/runs/wp7/cls/EO-hr-oof.npy")
    res = {}
    for held in ["G04", "G01", "G07"]:
        tr, te = g != held, g == held
        r = res.setdefault(held, {"cnn_oof": round(float(average_precision_score(y[te], oof[te])), 4)})
        for tag, X, Y in [("comp_only", f[tr], y[tr]), ("comp+ext", np.concatenate([f[tr], fe]), np.concatenate([y[tr], ye])),
                          ("ext_only", fe, ye)]:
            sc = StandardScaler().fit(X)
            clf = LogisticRegression(C=.01, max_iter=3000, class_weight="balanced").fit(sc.transform(X), Y)
            r[tag] = round(float(average_precision_score(y[te], clf.decision_function(sc.transform(f[te])))), 4)
        r["pos"] = int(y[te].sum())
    print(json.dumps(dict(arch=a.arch, per_group_AP=res)))


if __name__ == "__main__":
    main()
