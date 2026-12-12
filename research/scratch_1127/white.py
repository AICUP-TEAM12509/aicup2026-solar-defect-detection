import json, sys
from pathlib import Path
REPO = Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0, str(REPO / 'src'))
import numpy as np, cv2
from shapely import wkb as W
from aicup_solar import ir_blob
from aicup_solar.module_cls import module_quad
TE = 'D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
c = json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json', encoding='utf-8'))
s = json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json', encoding='utf-8'))
samples = {x['sample_id']: x for x in json.loads(c['samples'])['samples']}
out = {}
for k, it in s.items():
    if not it['colour']: continue
    rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(TE + k, np.uint8), 1), cv2.COLOR_BGR2RGB)
    mn = rgb.min(2).astype(np.float32)
    polys = [W.loads(bytes.fromhex(p['wkb'])) for p in samples[k]['instances']]
    feats = []
    for p in polys:
        crop = ir_blob._canonical(mn, module_quad(p))[0][2:-2, 2:-2]
        feats.append([float(crop.max()), float((crop > 200).sum()), float((crop > 230).sum())])
    out[k] = feats
json.dump(out, open('white.json', 'w'))
f = np.concatenate([np.array(v) for v in out.values()])
z = np.concatenate([np.array(s[k]['z']) for k in out]); p = np.concatenate([np.array(c['raw'][k]['anomaly']) for k in out])
print('modules', len(f), 'images', len(out))
for t in (150, 180, 200, 220, 240):
    m = f[:, 0] > t
    print(f'min-channel max>{t}: {m.sum():5d}  imgs with any {sum(1 for v in out.values() if max(x[0] for x in v) > t)}  z>=6 {int((m & (z >= 6)).sum())}  z<5 {int((m & (z < 5)).sum())}')
print('per-image median of module max', np.median([np.median([x[0] for x in v]) for v in out.values()]))
