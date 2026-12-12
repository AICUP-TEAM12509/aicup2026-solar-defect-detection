"""WP49: crack propagation across overlapping EO views + EO crack -> IR hotspot (paired frame), on top of a base.

validate: on training EO, link frames (thumbnail retrieval + ORB/RANSAC homography, as WP45/46), project every GT crack
  centroid into linked frames and report the GT label of the module it lands on (is a crack seen in one view labelled
  crack in the other?). Also reports the EO->IR paired-frame rule: GT crack centroid mapped by the fixed rig affine
  (fit on training pairs) -> GT IR label at that point.
apply: on a base submission, propagate every crack to the module its centroid projects onto in linked EO test frames
  (only solar_panel -> crack), and optionally (--ir-hot) map every EO crack to the paired IR frame and turn the
  solar_panel module containing that point into a hotspot (grey IR frames only unless --ir-colour). New anomalies take
  the most common base reason of the same class conditioned on paired-frame anomaly presence (as WP48). Reason-group
  guard before writing.
usage: python -I scripts/wp49_crack_views.py validate
       python -I scripts/wp49_crack_views.py apply --base submissions/c1.json --out submissions/v1.json [--ir-hot]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("D:/aicup-solar")
TRAIN = ROOT / "data/9_16_train_set/extracted/9_16_train_set"
TEST = ROOT / "data/9_30_test_set/extracted/9_30_test_set"
# EO (1920x1080) centroid -> IR (640x512) point; least squares on the 119 training pairs with one crack and one hotspot
# (median residual 3.4 px, ~1% of the module size)
RIG = [[0.447, 0.025, -98.921], [0.039, 0.514, -82.474]]


def link(images, topk=8, min_inliers=60):
    """images: {key: grey uint8} -> list of (ka, kb, H a->b)."""
    import cv2
    import numpy as np
    keys = sorted(images)
    th = np.stack([cv2.resize(images[k], (48, 27)).astype(np.float32).ravel() for k in keys])
    th -= th.mean(1, keepdims=True); th /= np.linalg.norm(th, axis=1, keepdims=True) + 1e-6
    S = th @ th.T; np.fill_diagonal(S, -1)
    orb = cv2.ORB_create(3000)
    kd = {k: orb.detectAndCompute(cv2.resize(images[k], (960, 540)), None) for k in keys}
    # keypoints live in the 960x540 resize; map them back to each image's own pixels (EO 1920x1080 -> x2, IR 640x512
    # -> x(2/3, 512/540)). A fixed x2 made every IR homography wrong (translations ~3x / 2.1x too large).
    sc = {k: np.float32([images[k].shape[1] / 960, images[k].shape[0] / 540]) for k in keys}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    out, done = [], set()
    for i, ka in enumerate(keys):
        for j in np.argsort(-S[i])[:topk]:
            kb = keys[j]
            if (kb, ka) in done or kd[ka][1] is None or kd[kb][1] is None:
                continue
            done.add((ka, kb))
            m = [q[0] for q in bf.knnMatch(kd[ka][1], kd[kb][1], k=2) if len(q) == 2 and q[0].distance < .75 * q[1].distance]
            if len(m) < 20:
                continue
            A = np.float32([kd[ka][0][x.queryIdx].pt for x in m]) * sc[ka]; B = np.float32([kd[kb][0][x.trainIdx].pt for x in m]) * sc[kb]
            H, mask = cv2.findHomography(A, B, cv2.RANSAC, 8.0)
            if H is None or mask.sum() < min_inliers:
                continue
            out.append((ka, kb, H)); out.append((kb, ka, np.linalg.inv(H)))
    return out


def project(H, pt):
    import numpy as np
    v = H @ np.array([pt[0], pt[1], 1.0])
    return v[:2] / v[2]


def module_at(polys, pt):
    from shapely.geometry import Point
    p = Point(pt)
    for i, poly in enumerate(polys):
        if poly.contains(p):
            return i
    return None


def read_grey(path):
    import cv2
    import numpy as np
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)


def validate(a):
    import numpy as np
    from shapely.geometry import Polygon
    eo = sorted((TRAIN / "train/EO/label").glob("*.json"))
    labs = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in eo}
    shapes = {k: [s for s in v["shapes"] if len(s["points"]) >= 3] for k, v in labs.items()}
    polys = {k: [Polygon(s["points"]).buffer(0) for s in v] for k, v in shapes.items()}
    imgs = {k: read_grey(TRAIN / "train/EO/image" / (k + ".jpg")) for k in labs}
    links = link(imgs, a.topk, a.min_inliers)
    st = Counter()
    for ka, kb, H in links:
        for s in shapes[ka]:
            if s["label"] != "crack":
                continue
            q = project(H, np.mean(s["points"], 0))
            if not (0 <= q[0] < 1920 and 0 <= q[1] < 1080):
                st["out_of_frame"] += 1
                continue
            i = module_at(polys[kb], q)
            st["view:" + (shapes[kb][i]["label"] if i is not None else "none")] += 1
    W = np.array(RIG)
    for k in labs:
        ir = json.loads((TRAIN / "train/IR/label" / (k + ".json")).read_text(encoding="utf-8"))
        ip = [(s["label"], Polygon(s["points"]).buffer(0)) for s in ir["shapes"] if len(s["points"]) >= 3]
        for s in shapes[k]:
            if s["label"] == "crack":
                q = W @ np.r_[np.mean(s["points"], 0), 1]
                i = module_at([p for _, p in ip], q)
                st["rig:" + (ip[i][0] if i is not None else "none")] += 1
    print(json.dumps(dict(frame_links=len(links) // 2, **st)))


def apply(a):
    import cv2
    import numpy as np
    from shapely.geometry import Polygon
    if a.out.exists():
        raise FileExistsError(a.out)
    base = json.loads(a.base.read_text(encoding="utf-8"))
    out = {k: [dict(o) for o in v] for k, v in base.items()}
    polys = {k: [Polygon(o["points"]).buffer(0) for o in v] for k, v in base.items()}
    eo = [k for k in base if "/EO/" in k]
    st = Counter()
    new = []
    if not a.no_views:
        imgs = {k: read_grey(TEST / k) for k in eo}
        links = link(imgs, a.topk, a.min_inliers)
        st["frame_links"] = len(links) // 2
        for ka, kb, H in links:
            for o in base[ka]:
                if o["label"] != "crack":
                    continue
                q = project(H, np.asarray(o["points"], float).mean(0))
                i = module_at(polys[kb], q) if (0 <= q[0] < 1920 and 0 <= q[1] < 1080) else None
                if i is not None and out[kb][i]["label"] == "solar_panel":
                    out[kb][i]["label"] = "crack"; new.append((kb, i)); st["view_added_crack"] += 1
    if a.ir_hot:
        W = np.array(RIG)
        for k in eo:
            kir = k.replace("/EO/", "/IR/")
            if kir not in out:
                continue
            if not a.ir_colour:
                v = cv2.imdecode(np.fromfile(str(TEST / kir), np.uint8), cv2.IMREAD_COLOR)
                if float(np.abs(v.astype(np.int16) - v.mean(2, keepdims=True)).mean()) >= 3:
                    st["ir_skip_colour"] += sum(o["label"] == "crack" for o in out[k])
                    continue
            for o in out[k]:
                if o["label"] != "crack":
                    continue
                q = W @ np.r_[np.asarray(o["points"], float).mean(0), 1]
                i = module_at(polys[kir], q)
                if i is None:
                    st["ir_no_module"] += 1
                elif out[kir][i]["label"] == "solar_panel":
                    out[kir][i]["label"] = "hotspot"; new.append((kir, i)); st["ir_added_hotspot"] += 1
                else:
                    st["ir_already_" + out[kir][i]["label"]] += 1

    def key(k):
        return k.split("/")[-1], ("IR" if "/IR/" in k else "EO")
    bk = {key(k): k for k in base}

    def paired_anom(d, k):
        name, mod = key(k)
        kb = bk.get((name, "EO" if mod == "IR" else "IR"))
        return kb is not None and any(o["label"] in ("hotspot", "crack") for o in d[kb])
    table, fallback = {}, {}
    for k, v in base.items():
        p = paired_anom(base, k)
        for o in v:
            if o["label"] in ("hotspot", "crack") and o.get("reason"):
                table.setdefault((o["label"], p), Counter())[o["reason"]] += 1
                fallback.setdefault(o["label"], Counter())[o["reason"]] += 1
    for k, i in new:
        lab = out[k][i]["label"]
        out[k][i]["reason"] = (table.get((lab, paired_anom(out, k))) or fallback[lab]).most_common(1)[0][0]
    before = {o["reason"] for v in base.values() for o in v if o.get("reason")}
    after = {o["reason"] for v in out.values() for o in v if o.get("reason")}
    if before - after:
        raise SystemExit(f"reason groups lost: {len(before - after)}")
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(**st, labels=dict(Counter(o["label"] for v in out.values() for o in v)), out=str(a.out))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["validate", "apply"])
    p.add_argument("--base", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--min-inliers", type=int, default=60)
    p.add_argument("--ir-hot", action="store_true")
    p.add_argument("--ir-colour", action="store_true")
    p.add_argument("--no-views", action="store_true")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    (validate if a.command == "validate" else apply)(a)


if __name__ == "__main__":
    main()
