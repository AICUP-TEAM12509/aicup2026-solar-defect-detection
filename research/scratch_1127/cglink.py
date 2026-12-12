"""Do the 200 colour-IR test frames share sites with the 496 grey-IR test frames?
Link via the paired EO frames (same number) and via IR directly (palette luminance vs grey), thumbnail top-k + ORB/RANSAC."""
import json, sys
from pathlib import Path
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
import cv2, numpy as np
from wp49_crack_views import read_grey, TEST
S = Path(__file__).parent
cols = set(json.loads((S / "col/cols.json").read_text()))
a15 = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json").read_text(encoding="utf-8"))
ir = sorted(k for k in a15 if "/IR/" in k)
eo = sorted(k for k in a15 if "/EO/" in k)
print(len(ir), len(eo), ir[:2], eo[:2])
cir = [k for k in ir if k in cols]; gir = [k for k in ir if k not in cols]
def eok(k): return k.replace("/IR/", "/EO/")
print("eo pairs exist", sum(eok(k) in a15 for k in ir))
def run(A, B, sz, topk=8):
    ia = {k: read_grey(TEST / k) for k in A}; ib = {k: read_grey(TEST / k) for k in B}
    def th(im):
        t = cv2.resize(im, (48, 27)).astype(np.float32).ravel(); t -= t.mean(); return t / (np.linalg.norm(t) + 1e-6)
    SS = np.stack([th(ia[k]) for k in A]) @ np.stack([th(ib[k]) for k in B]).T
    orb = cv2.ORB_create(3000); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    ka = {k: orb.detectAndCompute(cv2.resize(ia[k], sz), None) for k in A}
    kb = {k: orb.detectAndCompute(cv2.resize(ib[k], sz), None) for k in B}
    links = []
    for i, a in enumerate(A):
        if ka[a][1] is None: continue
        for j in np.argsort(-SS[i])[:topk]:
            b = B[j]
            if kb[b][1] is None: continue
            m = [q[0] for q in bf.knnMatch(ka[a][1], kb[b][1], k=2) if len(q) == 2 and q[0].distance < .75 * q[1].distance]
            if len(m) < 20: continue
            P = np.float32([ka[a][0][x.queryIdx].pt for x in m]); Q = np.float32([kb[b][0][x.trainIdx].pt for x in m])
            H, mk = cv2.findHomography(P, Q, cv2.RANSAC, 6.0)
            if H is not None and mk.sum() >= 60: links.append((a, b, int(mk.sum())))
    return links, SS
l1, S1 = run([eok(k) for k in cir], [eok(k) for k in gir], (960, 540))
print("EO colour->grey links", len(l1), "colour frames linked", len({a for a, _, _ in l1}), "max thumb corr", round(float(S1.max()), 3), "median best", round(float(np.median(S1.max(1))), 3))
l2, S2 = run([eok(k) for k in cir], [eok(k) for k in cir], (960, 540), topk=9)
l2 = [x for x in l2 if x[0] != x[1]]
print("EO colour->colour links", len(l2), "frames", len({a for a, _, _ in l2}))
l3, S3 = run([eok(k) for k in gir], [eok(k) for k in gir], (960, 540), topk=9)
l3 = [x for x in l3 if x[0] != x[1]]
print("EO grey->grey links", len(l3), "frames", len({a for a, _, _ in l3}))
nums = lambda L: sorted({int(Path(k).stem.split('_')[1]) for k in L})
c = nums(cir); print("colour frame numbers range", c[:5], c[-5:], "contiguous runs", sum(1 for i in range(1, len(c)) if c[i] != c[i-1] + 1) + 1)
json.dump(dict(cg=l1, cc=l2), open(S / "cglink.json", "w"))
