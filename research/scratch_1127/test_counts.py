import json, numpy as np
det = json.load(open('D:/aicup-solar/runs/wp25/test-det-scores.json'))
blob = json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json'))
z = []; d = []; sm = []
for sid, b in blob.items():
    if not b['colour']: continue
    z += b['z']; d += det[sid]['det']; sm += b['small']
z = np.array(z); d = np.array(d); ok = ~np.array(sm, bool)
print('colour modules', ok.sum(), 'frames', sum(b['colour'] for b in blob.values()))
print('z>=6', int((ok & (z >= 6)).sum()), 'z>=8', int((ok & (z >= 8)).sum()))
for t in (.05, .1, .15, .2, .3, .4, .5):
    print(f'det>={t}', int((ok & (d >= t)).sum()), 'of which z<6', int((ok & (d >= t) & (z < 6)).sum()), 'z>=6 & det<t', int((ok & (z >= 6) & (d < t)).sum()))
pv = dict(np.load(r'C:/Users/李尼克/AppData/Local/Temp/claude/4cfb0eafb46be2f4/833bfa02-a90b-4fec-9c61-81a3d2200feb/scratchpad/pv_val.npz'))
y = pv['label']; o = ~pv['small']
for t in (.02, .05, .1, .15, .2):
    m = o & (pv['y11s'] >= t) & (pv['y11s'] < t + .1 if t < .2 else pv['y11s'] < .3) & (pv['z'] < 6)
    print(f'PV band det [{t},..) z<6 n={m.sum()} P={(y & m).sum() / max(m.sum(), 1):.2f}')
print('PV per-frame modules', round(o.sum() / 600, 1), 'pos/frame', round((y & o).sum() / 600, 2), '| test colour modules/frame', round(ok.sum() / 200, 1))
