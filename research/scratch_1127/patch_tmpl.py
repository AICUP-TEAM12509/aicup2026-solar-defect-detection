s = open('tmpl_sim.py', encoding='utf-8').read()
old = '''        nn = [b for b, dist in zip(np.atleast_1d(nn), np.atleast_1d(dd)) if dist < 3 * L[a] and np.abs(Q[b] - Q[a]).max() < tol * L[a]]
        if len(nn) < 3: continue
        m = np.median(Q[nn], axis=0)'''
new = '''        al = []
        for b, dist in zip(np.atleast_1d(nn), np.atleast_1d(dd)):
            if dist >= 3 * L[a]: continue
            qb = min((np.roll(Q[b], r, 0) for r in range(4)), key=lambda x: np.abs(x - Q[a]).max())
            if np.abs(qb - Q[a]).max() < tol * L[a]: al.append(qb)
        if len(al) < 3: continue
        m = np.median(np.array(al), axis=0)'''
assert old in s
s = s.replace(old, new).replace('cfgs = [(8, .15), (8, .25), (16, .25), (4, .25)]', 'cfgs = [(4, .10), (4, .25), (8, .10)]')
open('tmpl_sim2.py', 'w', encoding='utf-8').write(s)
