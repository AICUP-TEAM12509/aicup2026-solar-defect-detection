import json, numpy as np, sys
from collections import Counter
from shapely import wkb
from shapely.geometry import Polygon
d = json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json', encoding='utf-8'))
s = json.loads(d['samples']) if isinstance(d['samples'], str) else d['samples']
ss = {x['sample_id']: x for x in s['samples']}
sub = json.load(open('submissions/a15.json', encoding='utf-8'))
cols = json.load(open(sys.argv[1] + '/col/cols.json'))
blob = json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json', encoding='utf-8'))
rows = []  # (key, a15 idx, label, cnn, z)
bad = 0
for k in cols:
    inst = ss[k]['instances']; an = d['raw'][k]['anomaly']
    assert len(inst) == len(an)
    gp = [wkb.loads(bytes.fromhex(i['wkb'])) for i in inst]
    z = blob[k]['z']
    for j, o in enumerate(sub[k]):
        p = Polygon(o['points']).buffer(0)
        best, bi = 0, None
        for i, g in enumerate(gp):
            if g.intersects(p):
                v = g.intersection(p).area / p.area
                if v > best: best, bi = v, i
        if bi is None or best < .5: bad += 1; continue
        rows.append((k, j, o['label'], an[bi], z[bi]))
print('unmatched', bad, 'rows', len(rows))
lab = np.array([r[2] == 'hotspot' for r in rows]); cnn = np.array([r[3] for r in rows]); z = np.array([r[4] for r in rows])
for t in [.5, .3, .1, .05, .02, .01]:
    m = cnn >= t
    print(f'cnn>={t}: {m.sum()} modules, of which a15 hotspot {(m & lab).sum()}, a15 panel {(m & ~lab).sum()}')
print('a15 colour hotspots', lab.sum(), 'cnn pct among them', np.percentile(cnn[lab], [25, 50, 75, 90]).round(4))
print('cnn pct among panels', np.percentile(cnn[~lab], [50, 90, 99, 99.9]).round(4))
json.dump(rows, open(sys.argv[1] + '/col/cnnrows.json', 'w'))
