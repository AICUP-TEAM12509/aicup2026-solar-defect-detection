import sys, json
import numpy as np
from sklearn.metrics import average_precision_score as AP
d = dict(np.load(sys.argv[1])); y = d['label']; ok = ~d['small']
print('modules', ok.sum(), 'pos', y[ok].sum())
for k in ('z', 'y11s', 'y26m'): print(k, 'AP', round(AP(y[ok], d[k][ok]), 3))
def rk(v): return (np.argsort(np.argsort(v)) + .5) / len(v)
for name, s in [('max rank z,11s', np.maximum(rk(d['z']), rk(d['y11s']))), ('mean rank', (rk(d['z']) + rk(d['y11s'])) / 2)]:
    print(name, round(AP(y[ok], s[ok]), 3))
def pr(m): n = int((m & ok).sum()); tp = int((m & ok & y).sum()); return f'n={n} tp={tp} P={tp/max(n,1):.2f}'
for t in (4, 5, 6, 8, 10): print(f'z>={t}', pr(d['z'] >= t))
for t in (.2, .3, .4, .5, .6): print(f'det11s>={t} & z<6', pr((d['y11s'] >= t) & (d['z'] < 6)), '| 26m', pr((d['y26m'] >= t) & (d['z'] < 6)))
for t in (3, 4, 5): print(f'z in [{t},6) & det11s>=.2', pr((d['z'] >= t) & (d['z'] < 6) & (d['y11s'] >= .2)))
# F1 of whole rule sets
def f1(m): tp = (m & ok & y).sum(); return round(2 * tp / ((m & ok).sum() + (y & ok).sum()), 3)
for name, m in [('z6', d['z'] >= 6), ('z6|det.4', (d['z'] >= 6) | (d['y11s'] >= .4)), ('z6|det.3', (d['z'] >= 6) | (d['y11s'] >= .3)),
                ('z6|det.2', (d['z'] >= 6) | (d['y11s'] >= .2)), ('det.3', d['y11s'] >= .3), ('z4|det.3', (d['z'] >= 4) | (d['y11s'] >= .3)),
                ('z8|det.3', (d['z'] >= 8) | (d['y11s'] >= .3))]:
    print(name, 'F1', f1(m), pr(m))
