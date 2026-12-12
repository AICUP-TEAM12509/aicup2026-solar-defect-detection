import sys, glob, os, numpy as np, json
from PIL import Image
R = 'D:/aicup-solar/data'
TR = R + '/9_16_train_set/extracted/9_16_train_set/train'
TE = R + '/9_30_test_set/extracted/9_30_test_set/test'

def feat(p):
    im = Image.open(p).convert('L')
    w, h = im.size
    a = np.asarray(im.resize((32, 32), Image.BILINEAR), np.float32).ravel()
    a = a - a.mean(); a /= (np.linalg.norm(a) + 1e-6)
    return a, (w, h)

out = {}
for mod in ['EO', 'IR']:
    tr = sorted(glob.glob(f'{TR}/{mod}/image/*.jpg')); te = sorted(glob.glob(f'{TE}/{mod}/image/*.jpg'))
    F = [feat(p) for p in tr]; G = [feat(p) for p in te]
    A = np.stack([f[0] for f in F]); B = np.stack([g[0] for g in G])
    S = B @ A.T
    j = S.argmax(1); best = S.max(1)
    same = np.array([G[i][1] == F[j[i]][1] for i in range(len(G))])
    hist = {t: int((best >= t).sum()) for t in [0.99, 0.98, 0.95, 0.9, 0.8]}
    print(mod, len(tr), len(te), hist, 'samesize@.95', int(((best >= .95) & same).sum()))
    out[mod] = [(os.path.basename(te[i]), os.path.basename(tr[j[i]]), float(best[i])) for i in range(len(te))]
json.dump(out, open(sys.argv[1], 'w'))
