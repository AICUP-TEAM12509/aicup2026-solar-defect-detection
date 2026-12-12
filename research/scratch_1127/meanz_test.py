"""Module-level mean-luminance robust z for test IR modules (from the submission geometry)."""
import json, sys
from pathlib import Path
REPO = Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0, str(REPO / 'src'))
import numpy as np, cv2
from shapely.geometry import Polygon
from aicup_solar import ir_blob
from aicup_solar.module_cls import module_quad
TE = 'D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
c = json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json', encoding='utf-8'))
s = json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json', encoding='utf-8'))
from shapely import wkb as W
samples = {x['sample_id']: x for x in json.loads(c['samples'])['samples']}
out = {}
for k, it in s.items():
    rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(TE + k, np.uint8), 1), cv2.COLOR_BGR2RGB)
    lum = ir_blob.thermal_intensity(rgb)
    polys = [W.loads(bytes.fromhex(p['wkb'])) for p in samples[k]['instances']]
    m = np.array([ir_blob._canonical(lum, module_quad(p))[0][3:-3, 4:-4].mean() for p in polys])
    med = np.median(m); mad = 1.4826 * np.median(np.abs(m - med)) + 1.0
    out[k] = dict(meanz=((m - med) / mad).tolist(), colour=it['colour'])
json.dump(out, open('test_meanz.json', 'w'))
for col in (True, False):
    z = np.concatenate([v['meanz'] for v in out.values() if v['colour'] == col])
    bz = np.concatenate([s[k]['z'] for k, v in out.items() if v['colour'] == col])
    print('colour' if col else 'grey', len(z), {t: int((z >= t).sum()) for t in (3, 4, 6, 8)}, 'meanz>=4 & blobz<5:', int(((z >= 4) & (bz < 5)).sum()))
