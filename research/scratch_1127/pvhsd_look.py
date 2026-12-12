import sys, collections, random
from pathlib import Path
import numpy as np, cv2
R = Path('D:/aicup-solar/external/pvhsd2025/x')
fs = sorted((R / 'train/images').glob('*.JPG')) + sorted((R / 'valid/images').glob('*.JPG'))
cap = collections.defaultdict(list)
for f in fs:
    a, b = f.stem.split('_')[:2]; cap[a].append((b, f))
print('files', len(fs), 'captures', len(cap), 'variant ids', collections.Counter(b for v in cap.values() for b, _ in v))
tr = {f.stem.split('_')[0] for f in (R / 'train/images').glob('*.JPG')}; va = {f.stem.split('_')[0] for f in (R / 'valid/images').glob('*.JPG')}
print('capture overlap train/valid', len(tr & va), len(tr), len(va))
sz = collections.Counter(cv2.imdecode(np.fromfile(str(f), np.uint8), 1).shape for f in fs[::40])
print(sz)
nb = []; wh = []
for f in fs:
    lab = f.parent.parent / 'labels' / (f.stem + '.txt')
    L = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
    nb.append(len(L)); wh += [(float(l[3]) * 640, float(l[4]) * 512) for l in L]
wh = np.array(wh); print('boxes/img', np.percentile(nb, [0, 25, 50, 75, 100]), 'box w,h px median', np.median(wh, 0), np.percentile(wh, [10, 90], 0).round(1))
random.seed(0); keys = random.sample(sorted(cap), 3)
tiles = []
for k in keys:
    row = []
    for b, f in sorted(cap[k])[:4]:
        im = cv2.imdecode(np.fromfile(str(f), np.uint8), 1)
        lab = f.parent.parent / 'labels' / (f.stem + '.txt'); H, W = im.shape[:2]
        for l in lab.read_text().splitlines():
            c, x, y, w, h = map(float, l.split()); cv2.rectangle(im, (int((x - w / 2) * W), int((y - h / 2) * H)), (int((x + w / 2) * W), int((y + h / 2) * H)), (0, 255, 0), 1)
        row.append(cv2.resize(im, (320, 256)))
    while len(row) < 4: row.append(np.zeros((256, 320, 3), np.uint8))
    tiles.append(np.hstack(row))
cv2.imwrite(sys.argv[1], np.vstack(tiles))
