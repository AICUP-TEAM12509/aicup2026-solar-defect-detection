import json, numpy as np, itertools
S = 'D:/aicup-solar/runs/wp7/submissions/'
cov = {r[0]: r[1] for r in json.load(open('cov.json'))}
subs = {'sub03': .072, 'probe-both01': .119, 'cand-wp12-d': .258, 'cand-wp12-blob8-cap20': .153, 'cand-wp19-blob6-synthkeep20': .287, 'cand-wp12-blob8-greyonly': .115}
def hot(name, lab='hotspot'):
    d = json.load(open(f'{S}{name}/{name}.json', encoding='utf-8'))
    return {(k, tuple(np.round(np.mean(p['points'], 0)).astype(int))) for k, v in d.items() for p in v if p['label'] == lab}
sets = {n: hot(n) for n in subs}
blob6 = hot('cand-wp12-blob6'); blob8 = hot('cand-wp12-blob8'); blob5 = hot('cand-wp12-blob5')
print({n: len(s) for n, s in sets.items()}, 'blob8', len(blob8), 'blob6', len(blob6), 'blob5', len(blob5))
cnn = sets['probe-both01']
def seg(a):
    dom = cov[a[0]]
    src = 'cnn' if a in cnn else ('z8' if a in blob8 else ('z6' if a in blob6 else 'z5'))
    return dom + '-' + src
allatoms = set().union(*sets.values()) | blob5
segs = sorted({seg(a) for a in allatoms})
print(segs)
A = np.array([[sum(seg(a) == g for a in sets[n]) for g in segs] for n in subs])
for n, row in zip(subs, A): print(f'{n:30s}', dict(zip(segs, row)))
print('blob5', {g: sum(seg(a) == g for a in blob5) for g in segs}, 'blob6', {g: sum(seg(a) == g for a in blob6) for g in segs})
json.dump(dict(segs=segs, A=A.tolist(), f1=list(subs.values()), blob5=[sum(seg(a) == g for a in blob5) for g in segs], blob6=[sum(seg(a) == g for a in blob6) for g in segs]), open('lbA.json', 'w'))
