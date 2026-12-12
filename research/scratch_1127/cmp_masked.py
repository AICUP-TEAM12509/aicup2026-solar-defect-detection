import json, numpy as np
blob = json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json'))
old = json.load(open('D:/aicup-solar/runs/wp25/test-det-scores.json'))
new = json.load(open('D:/aicup-solar/runs/wp28/test-det-scores-masked.json'))
z = []; a = []; b = []; sm = []
for sid, v in blob.items():
    if not v['colour']: continue
    z += v['z']; a += old[sid]['det']; b += new[sid]['det']; sm += v['small']
z, a, b = map(np.array, (z, a, b)); ok = ~np.array(sm, bool)
pv = dict(np.load('D:/aicup-solar/runs/wp28/pvhsd-val-modules.npz')); po = ~pv['small']; y = pv['label']
print('test colour non-small', ok.sum())
for t in (.2, .3, .4):
    print(f't={t} test rate old {((a>=t)&ok).mean()/ok.mean():.3f} new {((b>=t)&ok).mean()/ok.mean():.3f} | PV old {((pv["y11s"]>=t)&po).sum()/po.sum():.3f} new {((pv["masked"]>=t)&po).sum()/po.sum():.3f}',
          '| test added z<6 old', int(((a>=t)&ok&(z<6)).sum()), 'new', int(((b>=t)&ok&(z<6)).sum()), 'both', int(((a>=t)&(b>=t)&ok&(z<6)).sum()))
# matched-count precision on PV for added z<6 at test-matched budgets
for k in (300, 421, 600):
    for name in ('y11s', 'masked'):
        s = np.where(po & (pv['z'] < 6), pv[name], -1); idx = np.argsort(-s)[:k]
        print(f'PV top{k} added {name} P={y[idx].mean():.3f} thr={s[idx[-1]]:.3f}')
