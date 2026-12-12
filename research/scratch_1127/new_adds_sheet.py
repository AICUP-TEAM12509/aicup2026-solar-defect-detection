import json, sys, random
from pathlib import Path
import numpy as np, cv2
from shapely import wkb
cache = json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json', encoding='utf-8'))
S = {s['sample_id']: s for s in json.loads(cache['samples'])['samples']}
blob = json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json'))
old = json.load(open('D:/aicup-solar/runs/wp28/test-det-scores-y11s-fp.json'))
mean = json.load(open('D:/aicup-solar/runs/wp28/test-det-scores-mean.json'))
IMG = Path('D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set')
cands = []
for sid, v in blob.items():
    if not v['colour']: continue
    for j, (z, sm) in enumerate(zip(v['z'], v['small'])):
        if not sm and z < 6 and mean[sid]['det'][j] >= .2 and old[sid]['det'][j] < .2: cands.append((sid, j))
print('new-only adds', len(cands))
random.seed(1); pick = random.sample(cands, 24)
tiles = []
for sid, j in pick:
    im = cv2.imdecode(np.fromfile(str(IMG / sid), np.uint8), 1)
    p = wkb.loads(bytes.fromhex(S[sid]['instances'][j]['wkb']))
    x0, y0, x1, y1 = map(int, p.bounds); c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); r = max(x1 - x0, y1 - y0)
    a0, b0 = int(max(c[0] - r, 0)), int(max(c[1] - r, 0)); crop = im[b0:int(c[1] + r), a0:int(c[0] + r)].copy()
    cv2.polylines(crop, [(np.asarray(p.exterior.coords) - [a0, b0]).round().astype(np.int32)], True, (0, 255, 0), 1)
    crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_NEAREST)
    cv2.putText(crop, f"{mean[sid]['det'][j]:.2f}", (3, 14), 0, .45, (0, 255, 255), 1)
    tiles.append(crop)
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, 24, 8)]))
