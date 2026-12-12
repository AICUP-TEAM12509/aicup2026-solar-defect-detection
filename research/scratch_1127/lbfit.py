import json, numpy as np
from scipy.optimize import lsq_linear
d = json.load(open('lbA.json')); segs = d['segs']; A = np.array(d['A'], float); f1 = np.array(d['f1']); P = A.sum(1)
names = ['sub03', 'probe', 'd', 'cap20', 'synth', 'greyonly']
keep = [i for i, s in enumerate(segs) if A[:, i].sum() > 0]
for G in [300, 500, 800, 1000, 1500, 2000, 3000]:
    b = f1 * (P + G) / 2
    r = lsq_linear(A[:, keep], b, bounds=(0, 1))
    res = A[:, keep] @ r.x - b
    print(G, 'resid', np.round(res, 1), ' '.join(f'{segs[k]}={v:.2f}' for k, v in zip(keep, r.x)))
