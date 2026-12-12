import json, random, numpy as np, cv2
from shapely import wkb
TE = 'D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
d = json.load(open('D:/aicup-solar/runs/wp25/test-det-scores.json'))
b = json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json'))
c = json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json', encoding='utf-8'))
S = {s['sample_id']: s for s in json.loads(c['samples'])['samples']}
pool = [(k, i) for k in d if d[k]['colour'] for i, (x, z) in enumerate(zip(d[k]['det'], b[k]['z'])) if x >= .3 and z < 6]
random.seed(3); pick = random.sample(pool, 24)
tiles = []
for k, i in pick:
    im = cv2.imdecode(np.fromfile(TE + k, np.uint8), 1)
    p = wkb.loads(bytes.fromhex(S[k]['instances'][i]['wkb']))
    x0, y0, x1, y1 = map(int, p.bounds); m = 6
    crop = im[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
    crop = cv2.resize(crop, (120, 200), interpolation=cv2.INTER_NEAREST)
    cv2.putText(crop, f"{d[k]['det'][i]:.2f} z{b[k]['z'][i]:.0f}", (2, 196), 0, .4, (0, 255, 0), 1)
    tiles.append(crop)
rows = [np.hstack(tiles[j:j + 12]) for j in range(0, 24, 12)]
cv2.imwrite('C:/Users/李尼克/AppData/Local/Temp/claude/4cfb0eafb46be2f4/833bfa02-a90b-4fec-9c61-81a3d2200feb/scratchpad/det_new.jpg', np.vstack(rows))
