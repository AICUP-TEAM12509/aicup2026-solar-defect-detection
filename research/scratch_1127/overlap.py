"""Check whether test colour IR frames appear in PV-HSD-2025 (masked correlation of thumbnails)."""
import glob, json, sys
import cv2, numpy as np

W, H = 64, 52
def load(f):
    im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
    return im

test = sorted(glob.glob('D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/test/IR/image/*.jpg'))
tv, tm, tn = [], [], []
for f in test:
    im = load(f).astype(np.int16)
    if np.abs(im - im.mean(2, keepdims=True)).mean() < 3:
        continue
    g = cv2.resize(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.resize((im.max(2) > 8).astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA) > 250
    tv.append(g.ravel()); tm.append(m.ravel()); tn.append(f.split('/')[-1].split('\\')[-1])
tv, tm = np.array(tv), np.array(tm, np.float32)
pv = sorted(glob.glob('D:/aicup-solar/external/pvhsd2025/x/**/*.jpg', recursive=True))
P = []
for f in pv:
    im = load(f)
    if im is None: P.append(np.zeros(W * H, np.float32)); continue
    P.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32).ravel())
P = np.array(P)
best = []
for i in range(len(tv)):
    m = tm[i]; n = m.sum()
    if n < 200: best.append((-1, -1)); continue
    a = tv[i] * m; a = (a - a.sum() / n) * m; a /= np.sqrt((a ** 2).sum()) + 1e-6
    b = P * m; mu = b.sum(1, keepdims=True) / n; b = (b - mu) * m; b /= np.sqrt((b ** 2).sum(1, keepdims=True)) + 1e-6
    c = b @ a; j = int(c.argmax()); best.append((float(c[j]), j))
cs = np.array([b[0] for b in best])
print(json.dumps(dict(colour_test=len(tv), pvhsd=len(pv), ge95=int((cs >= .95).sum()), ge90=int((cs >= .90).sum()), ge80=int((cs >= .8).sum()), median=float(np.median(cs)))))
order = np.argsort(-cs)[:8]
for i in order: print(tn[i], round(cs[i], 3), pv[best[i][1]])
