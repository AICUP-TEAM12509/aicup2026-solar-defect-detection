"""WP46: apply WP45 multi-view fusion to the test colour IR frames on top of a base submission (a15).

1. For every IR object of the base (solar_panel or hotspot) on colour frames, score it with the two PV-HSD
   detectors (same association as WP25/WP44) -> det = mean of the two.
2. Link test IR frames by thumbnail retrieval + ORB/RANSAC (>= 60 inliers), match objects by projected centroid,
   fuse det by the mean over the object and its matches (WP45: AP +.015 overall, +.04-.06 on G02/G04).
3. Colour-frame objects: hotspot iff fused det >= --thr, otherwise solar_panel. Grey frames, EO and reasons of
   kept hotspots unchanged; new hotspots take the frame's (or global) most common hotspot reason.
A reason-group guard refuses to write if any reason present in the base disappears (text rule).
usage: python -I scripts/wp46_multiview_submit.py --base submissions/a15.json --thr .15 --out submissions/m1.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("D:/aicup-solar")
TEST = ROOT / "data/9_30_test_set/extracted/9_30_test_set"
WEIGHTS = [ROOT / "runs/wp25/y11s/weights/best.pt", ROOT / "runs/wp28/y11s-masked/weights/best.pt"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--thr", type=float, default=.15)
    p.add_argument("--min-inliers", type=int, default=60)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/wp46/test-obj-det.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    import cv2
    import numpy as np
    from shapely.geometry import Polygon
    base = json.loads(a.base.read_text(encoding="utf-8"))
    ir = [k for k in base if "/IR/" in k]
    imgs = {k: cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR) for k in ir}
    colour = {k: float(np.abs(v.astype(np.int16) - v.mean(2, keepdims=True)).mean()) >= 3 for k, v in imgs.items()}
    idx = {k: [i for i, o in enumerate(base[k]) if o["label"] in ("solar_panel", "hotspot")] for k in ir if colour[k]}
    if a.cache.exists():
        det = {k: np.array(v) for k, v in json.loads(a.cache.read_text(encoding="utf-8")).items()}
    else:
        from ultralytics import YOLO
        from aicup_solar.detector_fusion import associate_boxes
        models = [YOLO(str(w)) for w in WEIGHTS]
        det = {}
        for k, ii in idx.items():
            polys = [Polygon(base[k][i]["points"]).buffer(0) for i in ii]
            ds = []
            for m in models:
                r = m.predict(imgs[k], conf=.02, imgsz=640, verbose=False, device=0)[0]
                d, _, _ = associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
                ds.append(np.asarray(d, float))
            det[k] = (ds[0] + ds[1]) / 2
        a.cache.parent.mkdir(parents=True, exist_ok=True)
        a.cache.write_text(json.dumps({k: v.tolist() for k, v in det.items()}), encoding="utf-8")
    keys = sorted(idx)
    cents = {k: np.array([np.asarray(base[k][i]["points"], float).mean(0) for i in idx[k]]) for k in keys}
    diag = {k: np.array([np.linalg.norm(np.ptp(np.asarray(base[k][i]["points"], float), 0)) for i in idx[k]]) for k in keys}
    grey = {k: cv2.cvtColor(imgs[k], cv2.COLOR_BGR2GRAY) for k in keys}
    th = np.stack([cv2.resize(grey[k], (48, 36)).astype(np.float32).ravel() for k in keys])
    th -= th.mean(1, keepdims=True); th /= np.linalg.norm(th, axis=1, keepdims=True) + 1e-6
    S = th @ th.T; np.fill_diagonal(S, -1)
    orb = cv2.ORB_create(3000); kd = {k: orb.detectAndCompute(grey[k], None) for k in keys}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    links = {}; done = set(); pairs = 0
    for i, ka in enumerate(keys):
        for j in np.argsort(-S[i])[:a.topk]:
            kb = keys[j]
            if (kb, ka) in done or kd[ka][1] is None or kd[kb][1] is None or not len(cents[ka]) or not len(cents[kb]):
                continue
            done.add((ka, kb))
            m = [q[0] for q in bf.knnMatch(kd[ka][1], kd[kb][1], k=2) if len(q) == 2 and q[0].distance < .75 * q[1].distance]
            if len(m) < 20:
                continue
            A = np.float32([kd[ka][0][x.queryIdx].pt for x in m]); B = np.float32([kd[kb][0][x.trainIdx].pt for x in m])
            H, mask = cv2.findHomography(A, B, cv2.RANSAC, 4.0)
            if H is None or mask.sum() < a.min_inliers:
                continue
            pairs += 1
            proj = cv2.perspectiveTransform(cents[ka][None].astype(np.float32), H)[0]
            D = np.linalg.norm(proj[:, None] - cents[kb][None], axis=2)
            used = set()
            for r in np.argsort(D.min(1)):
                c = int(D[r].argmin())
                if c in used or D[r, c] > .35 * diag[ka][r]:
                    continue
                used.add(c)
                links.setdefault((ka, r), []).append((kb, c)); links.setdefault((kb, c), []).append((ka, int(r)))
    fused = {k: det[k].copy() for k in keys}
    for (k, r), vs in links.items():
        fused[k][r] = np.mean([det[k][r]] + [det[kb][c] for kb, c in vs])
    reasons = Counter(o["reason"] for k in base for o in base[k] if o["label"] == "hotspot")
    out = {k: [dict(o) for o in v] for k, v in base.items()}
    st = Counter()
    for k in keys:
        fr = Counter(o["reason"] for o in base[k] if o["label"] == "hotspot").most_common(1)
        for r, i in enumerate(idx[k]):
            o = out[k][i]; want = fused[k][r] >= a.thr
            if want == (det[k][r] >= a.thr):
                continue  # only act where fusion flips the single-frame decision; base pipeline decides the rest
            if want and o["label"] != "hotspot":
                o["label"] = "hotspot"; o["reason"] = (fr or reasons.most_common(1))[0][0]; st["added"] += 1
            elif not want and o["label"] == "hotspot":
                o["label"] = "solar_panel"; o.pop("reason", None); st["removed"] += 1
            st["unfused_would_be_hot"] += int(det[k][r] >= a.thr)
    before = {o["reason"] for v in base.values() for o in v if o.get("reason")}
    after = {o["reason"] for v in out.values() for o in v if o.get("reason")}
    if before - after:
        raise SystemExit(f"reason groups lost: {len(before - after)}")
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(**st, frame_pairs=pairs, linked_objects=len(links), colour_frames=len(keys),
                          labels=dict(Counter(o["label"] for v in out.values() for o in v)), out=str(a.out))))


if __name__ == "__main__":
    main()
