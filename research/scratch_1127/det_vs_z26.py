import json, numpy as np
d = json.load(open('D:/aicup-solar/runs/wp25/test-det-scores-y26m.json'))
b = json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json'))
for col in (True, False):
    D = np.concatenate([d[k]['det'] for k in d if d[k]['colour'] == col]); Z = np.concatenate([b[k]['z'] for k in d if d[k]['colour'] == col])
    S = np.concatenate([b[k]['small'] for k in d if d[k]['colour'] == col]).astype(bool)
    print('colour' if col else 'grey', 'modules', len(D))
    for t in (.2, .3, .4, .5):
        p = D >= t
        print(f' det>={t}: n {p.sum()}  of which z>=8 {(p & (Z >= 8)).sum()} z6-8 {(p & (Z >= 6) & (Z < 8)).sum()} z<6 {(p & (Z < 6)).sum()}')
    for t in (6, 8):
        p = (Z >= t) & ~S; print(f' z>={t}: n {p.sum()}  det>=.3 {(p & (D >= .3)).sum()}  det<.1 {(p & (D < .1)).sum()}')
    if col:
        print(' spearman', round(float(np.corrcoef(np.argsort(np.argsort(D)), np.argsort(np.argsort(Z)))[0, 1]), 3))
