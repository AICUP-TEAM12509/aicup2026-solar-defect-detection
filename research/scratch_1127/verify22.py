import json, numpy as np
S = 'D:/aicup-solar/runs/wp7/submissions/'
cov = {r[0]: r[1] for r in json.load(open('cov.json'))}
def load(n):
    d = json.load(open(f'{S}{n}/{n}.json', encoding='utf-8'))
    return {(k, tuple(np.round(np.mean(p['points'], 0), 1)), p['label']) for k, v in d.items() for p in v}
b6 = load('cand-wp12-blob6'); g6 = load('cand-wp22-gate-z6')
geo = lambda s: {(k, c) for k, c, _ in s}
print('geometry identical:', geo(b6) == geo(g6))
ch = [(x, y) for x in b6 for y in g6 if False]
lab6 = {(k, c): l for k, c, l in b6}; labg = {(k, c): l for k, c, l in g6}
from collections import Counter
diff = Counter((cov.get(k, 'EO'), lab6[(k, c)], labg[(k, c)]) for (k, c) in lab6 if lab6[(k, c)] != labg[(k, c)])
print(diff)
