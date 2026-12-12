"""WP45: does multi-view fusion help? Training IR, WP44 per-module detector scores (ironbow render, GT modules).

Frames are linked by thumbnail retrieval + ORB/RANSAC homography (>= --min-inliers). A module in frame a is
matched to the module in frame b whose centroid is nearest to its projected centroid (within 0.35 of the module
diagonal, one-to-one by distance). Then each module's detector score is fused with its matches (mean / median)
and AP / label consistency are compared with the single-frame score. Uses training labels only.
usage: python -I scripts/wp45_multiview.py
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path("D:/aicup-solar")
TRAIN = ROOT / "data/9_16_train_set/extracted/9_16_train_set"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-inliers", type=int, default=60)
    p.add_argument("--topk", type=int, default=8)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    import cv2
    import numpy as np
    from sklearn.metrics import average_precision_score
    frames = json.loads((ROOT / "runs/wp35/comp/frames.json").read_text(encoding="utf-8"))
    z = np.load(ROOT / "runs/wp44/modules.npz")
    det = (z["d0"] + z["d1"]) / 2; hot = z["hot"]; fidx = z["frame"]
    # rebuild centroids / diagonals in the same order as WP44 extract
    cents, diags, keep_frames = [], [], []
    for fi, fr in enumerate(frames):
        lab = json.loads((TRAIN / fr["sid"].replace("/image/", "/label/").replace(".jpg", ".json")).read_text(encoding="utf-8"))
        shapes = [s for s in lab["shapes"] if s["label"] in ("solar_panel", "hotspot") and len(s["points"]) >= 3]
        for s in shapes:
            pts = np.asarray(s["points"], float)
            cents.append(pts.mean(0)); diags.append(np.linalg.norm(pts.max(0) - pts.min(0)))
    cents = np.array(cents); diags = np.array(diags)
    assert len(cents) == len(det), (len(cents), len(det))
    by_frame = {f: np.nonzero(fidx == f)[0] for f in np.unique(fidx)}
    fl = sorted(by_frame)
    ims = {f: cv2.imdecode(np.fromfile(str(TRAIN / frames[f]["sid"]), np.uint8), cv2.IMREAD_GRAYSCALE) for f in fl}
    th = np.stack([cv2.resize(ims[f], (48, 36)).astype(np.float32).ravel() for f in fl])
    th -= th.mean(1, keepdims=True); th /= np.linalg.norm(th, axis=1, keepdims=True) + 1e-6
    S = th @ th.T; np.fill_diagonal(S, -1)
    orb = cv2.ORB_create(3000); kd = {f: orb.detectAndCompute(ims[f], None) for f in fl}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    links = {}  # module -> list of matched modules
    n_pairs = 0
    done = set()
    for i, fa in enumerate(fl):
        for j in np.argsort(-S[i])[:a.topk]:
            fb = fl[j]
            if (fb, fa) in done or kd[fa][1] is None or kd[fb][1] is None:
                continue
            done.add((fa, fb))
            m = [q[0] for q in bf.knnMatch(kd[fa][1], kd[fb][1], k=2) if len(q) == 2 and q[0].distance < .75 * q[1].distance]
            if len(m) < 20:
                continue
            A = np.float32([kd[fa][0][x.queryIdx].pt for x in m]); B = np.float32([kd[fb][0][x.trainIdx].pt for x in m])
            H, mask = cv2.findHomography(A, B, cv2.RANSAC, 4.0)
            if H is None or mask.sum() < a.min_inliers:
                continue
            n_pairs += 1
            ia, ib = by_frame[fa], by_frame[fb]
            proj = cv2.perspectiveTransform(cents[ia][None].astype(np.float32), H)[0]
            D = np.linalg.norm(proj[:, None] - cents[ib][None], axis=2)
            used = set()
            for r in np.argsort(D.min(1)):
                c = int(D[r].argmin())
                if c in used or D[r, c] > .35 * diags[ia[r]]:
                    continue
                used.add(c)
                links.setdefault(int(ia[r]), []).append(int(ib[c])); links.setdefault(int(ib[c]), []).append(int(ia[r]))
    linked = np.array(sorted(links))
    agree = np.mean([hot[k] == hot[v] for k, vs in links.items() for v in vs])
    fused_mean = det.copy(); fused_med = det.copy(); fused_min = det.copy()
    for k, vs in links.items():
        s = det[[k] + vs]
        fused_mean[k] = s.mean(); fused_med[k] = np.median(s); fused_min[k] = np.sort(s)[len(s) // 2 - (len(s) % 2 == 0)]
    res = dict(frame_pairs=n_pairs, modules=len(det), linked_modules=len(linked),
               linked_hot=int(hot[linked].sum()), label_agreement=round(float(agree), 4))
    for name, sc in [("single", det), ("mean", fused_mean), ("median", fused_med)]:
        res[f"AP_{name}_all"] = round(float(average_precision_score(hot, sc)), 4)
        res[f"AP_{name}_linked"] = round(float(average_precision_score(hot[linked], sc[linked])), 4)
        for g in ["G02", "G04"]:
            m = z["group"] == g
            res[f"AP_{name}_{g}"] = round(float(average_precision_score(hot[m], sc[m])), 4)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
