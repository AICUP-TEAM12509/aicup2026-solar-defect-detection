import json, numpy as np
S = 'D:/aicup-solar/runs/wp7/submissions/'
def cr(n):
    d = json.load(open(f'{S}{n}/{n}.json', encoding='utf-8'))
    return {(k, tuple(np.round(np.mean(p['points'], 0)).astype(int))) for k, v in d.items() for p in v if p['label'] == 'crack'}
names = ['sub03', 'probe-both01', 'cand-wp12-d', 'cand-wp19-blob6-synthkeep20', 'cand-wp12-blob6']
sets = {n: cr(n) for n in names}
for a in names:
    print(f'{a:30s}', len(sets[a]), [len(sets[a] & sets[b]) for b in names])
c = json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json', encoding='utf-8'))
from shapely import wkb as W
samples = {x['sample_id']: x for x in json.loads(c['samples'])['samples']}
def info(a):
    k, ctr = a; inst = samples[k]['instances']; raw = c['raw'][k]
    j = int(np.argmin([np.hypot(*(np.array(W.loads(bytes.fromhex(i['wkb'])).centroid.coords[0]) - ctr)) for i in inst]))
    pol = W.loads(bytes.fromhex(inst[j]['wkb']))
    return k, round(raw['anomaly'][j], 4), np.round(raw.get('causes', [[0]])[j], 2).tolist() if 'causes' in raw else None, int(pol.area)
old24 = sets['sub03']; syn = sets['cand-wp19-blob6-synthkeep20']
print('dropped 4:'); [print(' ', info(a)) for a in sorted(old24 - syn)]
print('kept 20:'); [print(' ', info(a)) for a in sorted(old24 & syn)]
from collections import Counter
print('images of 72:', Counter(k for k, _ in sets['probe-both01']).most_common(12))
names3 = ['conductive', 'surface', 'impact']
for n in ['probe-both01', 'cand-wp12-d']:
    rows = [info(a) for a in sets[n]]
    cnt = Counter(names3[int(np.argmax(r[2]))] for r in rows)
    print(n, dict(cnt), 'impact areas', sorted(r[3] for r in rows if np.argmax(r[2]) == 2)[:5], '...')
    extra = sets[n] - sets['sub03']
    print('  ranks25+ causes', dict(Counter(names3[int(np.argmax(info(a)[2]))] for a in extra)))
