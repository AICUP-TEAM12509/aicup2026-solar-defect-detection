"""WP51: a second whole-image crack detector (ultralytics YOLO, axis-aligned boxes like the official PRB-FPN baseline),
trained on ALL training EO frames, to ensemble with the official detector on test EO.

build:   training EO labelme -> YOLO dataset (crack boxes only, class 0; frames without cracks kept as negatives).
         Images are hard-linked (same drive). val = the G01/G07 frames (also in train; monitoring only, not a holdout).
train:   ultralytics train (defaults: yolo11m, imgsz 1280, 80 epochs, batch 4).
predict: test EO -> labels/*.txt (cls xc yc w h conf, conf >= .01), same format as the WP50 PRB-FPN runs, so
         scripts/wp50_crack_tta_views.py can read it as another run.
apply:   crack-only base (c1) + modules the YOLO model and the official detector agree on -> then run
         wp49_crack_views.py apply --ir-hot on the result (as c1 -> v1).
Data, weights and predictions stay under D:/aicup-solar (never in Git).
usage: python -I scripts/wp51_crack_yolo.py build|train|predict [--model yolo11m.pt] [--imgsz 1280] [--epochs 80]
       python -I scripts/wp51_crack_yolo.py apply --base submissions/c1.json --yolo-dirs <pred labels dir> --t-yolo .25 --t-off .05 --out ...
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path("D:/aicup-solar")
TRAIN = ROOT / "data/9_16_train_set/extracted/9_16_train_set/train/EO"
TEST = ROOT / "data/9_30_test_set/extracted/9_30_test_set/test/EO/image"
GROUPS = ROOT / "data/SolarDefectDataset_supplement/extracted/SolarDefectDataset_supplement/train_groups.csv"
OUT = ROOT / "runs/wp51"


def build(a):
    ds = OUT / "ds"
    if ds.exists():
        raise FileExistsError(ds)
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(GROUPS.open(encoding="utf-8"))}
    n = dict(images=0, boxes=0, val=0)
    for split in ("train", "val"):
        (ds / "images" / split).mkdir(parents=True)
        (ds / "labels" / split).mkdir(parents=True)
    for f in sorted((TRAIN / "label").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        w, h = d["imageWidth"], d["imageHeight"]
        rows = []
        for s in d["shapes"]:
            if s["label"] != "crack" or len(s["points"]) < 3:
                continue
            xs = [p[0] for p in s["points"]]; ys = [p[1] for p in s["points"]]
            x0, x1 = max(min(xs), 0), min(max(xs), w); y0, y1 = max(min(ys), 0), min(max(ys), h)
            rows.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n")
        img = TRAIN / "image" / (f.stem + ".jpg")
        splits = ["train"] + (["val"] if grp[f.stem] in ("G01", "G07") else [])
        for split in splits:
            os.link(img, ds / "images" / split / img.name)
            (ds / "labels" / split / (f.stem + ".txt")).write_text("".join(rows))
        n["images"] += 1; n["boxes"] += len(rows); n["val"] += "val" in splits
    (ds / "data.yaml").write_text(f"path: {ds.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: crack\n")
    print(json.dumps(n))


def train(a):
    from ultralytics import YOLO
    os.chdir(ROOT / "weights/ultralytics")  # AMP check looks for yolo11n.pt in cwd
    init = Path(a.init) if a.init else ROOT / "weights/ultralytics" / a.model
    m = YOLO(str(init))
    extra = dict(lr0=a.lr0, warmup_epochs=0) if a.lr0 else {}
    m.train(data=str(OUT / "ds/data.yaml"), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, workers=2, seed=0,
            project=str(OUT), name=a.name, exist_ok=False, fliplr=.5, flipud=.5, mosaic=a.mosaic,
            close_mosaic=10 if a.mosaic else 0, plots=False, verbose=False, **extra)


def predict(a):
    from ultralytics import YOLO
    w = OUT / a.name / "weights" / "best.pt"
    out = OUT / f"pred_{a.name}_{a.imgsz}" / "labels"
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    m = YOLO(str(w))
    imgs = sorted(TEST.glob("*.jpg"))
    for i in range(0, len(imgs), 16):
        for r in m.predict([str(p) for p in imgs[i:i + 16]], imgsz=a.imgsz, conf=.01, iou=.45, verbose=False, augment=a.augment):
            b = r.boxes
            lines = [f"0 {x:.6f} {y:.6f} {bw:.6f} {bh:.6f} {c:.5f}\n" for (x, y, bw, bh), c in zip(b.xywhn.tolist(), b.conf.tolist())]
            (out / (Path(r.path).stem + ".txt")).write_text("".join(lines))
    print(json.dumps(dict(out=str(out), boxes=sum(len(f.read_text().splitlines()) for f in out.glob("*.txt")))))


def module_scores(base, dirs, min_iou=.3):
    """{EO key: per-module max conf over the label dirs of boxes with IoU >= min_iou}."""
    import numpy as np
    from shapely.geometry import Polygon, box
    eo = [k for k in base if "/EO/" in k]
    polys = {k: [Polygon(o["points"]).buffer(0) for o in base[k]] for k in eo}
    s = {k: np.zeros(len(base[k])) for k in eo}
    for d in dirs:
        for k in eo:
            f = Path(d) / (Path(k).stem + ".txt")
            if not f.exists():
                continue
            for line in f.read_text().split("\n"):
                if not line.strip():
                    continue
                _, x, y, w, h, conf = map(float, line.split())
                b = box((x - w / 2) * 1920, (y - h / 2) * 1080, (x + w / 2) * 1920, (y + h / 2) * 1080)
                for i, pp in enumerate(polys[k]):
                    if pp.intersects(b) and pp.intersection(b).area / (pp.union(b).area + 1e-9) >= min_iou:
                        s[k][i] = max(s[k][i], conf)
    return s


def apply(a):
    """base (crack-only official c1/c3) + modules where YOLO >= --t-yolo and official (max over WP50 runs) >= --t-off,
    or YOLO >= --t-yolo-alone; new cracks get the base's most common crack reason for the same paired-IR-anomaly state.
    The result is meant to go through wp49_crack_views.py apply (views + grey-IR hotspot), like c1 -> v1."""
    from collections import Counter
    if a.out.exists():
        raise FileExistsError(a.out)
    base = json.loads(a.base.read_text(encoding="utf-8"))
    off = module_scores(base, [ROOT / "runs/wp50" / r / "labels" for r in ("eo_1280_plain", "eo_1280_aug", "eo_1600_plain", "eo_960_plain")])
    yo = module_scores(base, [Path(d) for d in a.yolo_dirs])
    out = {k: [dict(o) for o in v] for k, v in base.items()}
    st = Counter()
    for k in yo:
        for i, o in enumerate(base[k]):
            st[f"base_{o['label']}_yolo>={a.t_yolo}"] += yo[k][i] >= a.t_yolo
            if o["label"] != "solar_panel":
                continue
            if (yo[k][i] >= a.t_yolo and off[k][i] >= a.t_off) or yo[k][i] >= a.t_yolo_alone:
                kir = k.replace("/EO/", "/IR/")
                paired = kir in base and any(x["label"] in ("hotspot", "crack") for x in base[kir])
                same = Counter(x["reason"] for kk, v in base.items() if "/EO/" in kk for x in v if x["label"] == "crack" and x.get("reason")
                               and (kk.replace("/EO/", "/IR/") in base and any(y["label"] in ("hotspot", "crack") for y in base[kk.replace("/EO/", "/IR/")])) == paired)
                if not same:
                    same = Counter(x["reason"] for v in base.values() for x in v if x["label"] == "crack" and x.get("reason"))
                out[k][i]["label"] = "crack"; out[k][i]["reason"] = same.most_common(1)[0][0]
                st["added_agree" if yo[k][i] < a.t_yolo_alone else "added_alone"] += 1
    before = {o["reason"] for v in base.values() for o in v if o.get("reason")}
    after = {o["reason"] for v in out.values() for o in v if o.get("reason")}
    if before - after:
        raise SystemExit("reason groups lost")
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(**st, labels=dict(Counter(o["label"] for v in out.values() for o in v)), out=str(a.out))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build", "train", "predict", "apply"])
    p.add_argument("--base", type=Path)
    p.add_argument("--yolo-dirs", nargs="*", default=[])
    p.add_argument("--t-yolo", type=float, default=.25)
    p.add_argument("--t-off", type=float, default=.05)
    p.add_argument("--t-yolo-alone", type=float, default=1.1)
    p.add_argument("--out", type=Path)
    p.add_argument("--model", default="yolo11m.pt")
    p.add_argument("--name", default="y11m-1280")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--init", help="start from these weights (fine-tune) instead of --model")
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--lr0", type=float)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    dict(build=build, train=train, predict=predict, apply=apply)[a.command](a)


if __name__ == "__main__":
    main()
