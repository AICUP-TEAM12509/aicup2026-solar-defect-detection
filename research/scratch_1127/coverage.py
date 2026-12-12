"""Label-free geometry check: predicted quads vs non-black mask (≈ union of GT modules)."""
import json, sys
import numpy as np, cv2
TE = 'D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
TR = 'D:/aicup-solar/data/9_16_train_set/extracted/9_16_train_set/'
d = json.load(open(sys.argv[1], encoding='utf-8'))
rows = []
for key, preds in d.items():
    img = cv2.imdecode(np.fromfile(TE + key, np.uint8), cv2.IMREAD_COLOR)
    mask = img.max(2) > 10
    colour = float(np.abs(img[..., 0].astype(int) - img[..., 2].astype(int))[mask].mean()) > 8 if mask.any() else False
    pm = np.zeros(mask.shape, np.uint8)
    for p in preds:
        cv2.fillPoly(pm, [np.round(np.array(p['points'])).astype(np.int32)], 1)
    pm = pm.astype(bool)
    cov = (pm & mask).sum() / max(mask.sum(), 1); over = (pm & ~mask).sum() / max(pm.sum(), 1)
    nh = sum(p['label'] == 'hotspot' for p in preds)
    rows.append((key, 'EO' if '/EO/' in key else ('IRc' if colour else 'IRg'), len(preds), nh, cov, over))
json.dump(rows, open(sys.argv[2], 'w'))
for g in ['EO', 'IRg', 'IRc']:
    r = [x for x in rows if x[1] == g]
    cov = np.array([x[4] for x in r]); over = np.array([x[5] for x in r])
    print(g, len(r), 'modules', sum(x[2] for x in r), 'hot', sum(x[3] for x in r), 'coverage mean %.3f p10 %.3f' % (cov.mean(), np.percentile(cov, 10)), 'outside %.3f' % over.mean(), 'imgs cov<.8:', int((cov < .8).sum()))
