import sys, json, collections
from pathlib import Path
REPO = Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0, str(REPO / 'src'))
import numpy as np, cv2
from aicup_solar.schema import samples_from_json
from aicup_solar import ir_blob
from aicup_solar.causes import cause
from aicup_solar.module_split import read_rgb
from aicup_solar.module_cls import module_quad

root = Path('D:/aicup-solar/runs/wp7')
samples = [s for s in samples_from_json((root / 'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality'] == 'IR']
rows = []  # group, label, cause, z, area, meanz
for s in samples:
    inst = s.instances
    if not inst: continue
    rgb = read_rgb(s.images['image'].uri)
    polys = [i.polygon for i in inst]
    sc = ir_blob.module_scores(rgb, polys)
    lum = ir_blob.thermal_intensity(rgb)
    means = np.array([ir_blob._canonical(lum, module_quad(p))[0][2:-2, 2:-2].mean() for p in polys])
    med = np.median(means); mad = 1.4826 * np.median(np.abs(means - med)) + 1e-3
    # string-level: max over thirds along the short axis of the canonical crop
    for k, i in enumerate(inst):
        c = cause(i.label, i.text or '') if i.label == 'hotspot' else '-'
        rows.append((s.metadata.get('group', '?'), i.label, c, float(sc['z'][k]), float(sc['area'][k]), float((means[k] - med) / mad)))
json.dump(rows, open(sys.argv[1], 'w'))
cnt = collections.Counter((r[0], r[2]) for r in rows if r[1] == 'hotspot')
print(sorted(cnt.items()))
for c in ['panel_break', 'internal', 'diode', 'cell_crack']:
    zs = np.array([r[3] for r in rows if r[2] == c]); ms = np.array([r[5] for r in rows if r[2] == c])
    if len(zs): print(c, len(zs), 'z>=8 %.2f z>=6 %.2f  meanz>=3 %.2f' % ((zs >= 8).mean(), (zs >= 6).mean(), (ms >= 3).mean()))
