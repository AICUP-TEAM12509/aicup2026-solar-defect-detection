"""Module-level hotspot ranking on training IR: YOLO spot detector (external data) vs blob z.

Renders = grey (as is) and 'pal' (grey -> test ironbow palette curve, JPEG q90).
Module score = max detector confidence of boxes whose centre lies inside the module (inner 90%).
usage: python -I det_eval.py <weights.pt> [conf]
"""
import sys, json
from pathlib import Path
REPO = Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0, str(REPO / 'src'))
import numpy as np, cv2
from shapely.geometry import Point
from shapely import affinity
from aicup_solar import ir_blob
from aicup_solar.schema import samples_from_json
from aicup_solar.module_split import read_rgb
HERE = Path(__file__).parent
CURVE = np.load(HERE / 'test_palette_curve.npy')
weights = sys.argv[1]; conf = float(sys.argv[2]); IMGSZ = int(sys.argv[3])
from ultralytics import YOLO
model = YOLO(weights)
ss = [s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality'] == 'IR' and s.instances]

def ap(y, s):
    o = np.argsort(-s, kind='stable'); y = y[o]; tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1) * y).sum() / max(y.sum(), 1))

def render(rgb, mode):
    if mode == 'grey':
        return rgb
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); fg = rgb.max(2) > 10
    col = np.clip(CURVE[g], 0, 255).astype(np.uint8); col[~fg] = 0
    return cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg', cv2.cvtColor(col, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1), cv2.COLOR_BGR2RGB)

out = {}
for mode in ('pal',):
    Y, G, D, Z = [], [], [], []
    for s in ss:
        rgb = render(read_rgb(s.images['image'].uri), mode)
        hot = [i.polygon for i in s.instances if i.label == 'hotspot']; P, L = [], []
        for i in s.instances:
            if i.label == 'solar_panel' and any(i.polygon.intersection(h).area > .5 * min(i.polygon.area, h.area) for h in hot):
                continue
            P.append(i.polygon); L.append(i.label == 'hotspot')
        r = model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), conf=conf, imgsz=IMGSZ, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy()
        cen = [Point((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in b]
        sc = []
        for p in P:
            q = affinity.scale(p, .9, .9)
            v = [ci for pt, ci in zip(cen, c) if q.contains(pt)]
            sc.append(max(v) if v else 0.)
        z = ir_blob.module_scores(rgb, P)['z']
        Y += L; G += [s.group_id] * len(P); D += sc; Z += list(z)
    Y = np.array(Y, int); G = np.array(G); D = np.array(D); Z = np.array(Z)
    out[mode] = dict(y=Y.tolist(), g=G.tolist(), det=D.tolist(), z=Z.tolist())
    for name, sc in (('det', D), ('blobz', Z), ('det+z', D + np.clip(Z, 0, 20) / 20)):
        per = {g: round(ap(Y[G == g], sc[G == g]), 3) for g in sorted(set(G)) if Y[G == g].sum()}
        print(mode, name, 'AP %.3f' % ap(Y, sc), per, flush=True)
    for t in (.1, .25, .4, .55):
        p = D >= t; tp = (p & (Y == 1)).sum(); print(mode, f'det>={t}', 'n', p.sum(), 'P %.2f' % (tp / max(p.sum(), 1)), 'R %.2f' % (tp / Y.sum()), 'F1 %.3f' % (2 * tp / (p.sum() + Y.sum())))
    for t in (6, 8):
        p = Z >= t; tp = (p & (Y == 1)).sum(); print(mode, f'z>={t}', 'n', p.sum(), 'P %.2f' % (tp / max(p.sum(), 1)), 'R %.2f' % (tp / Y.sum()), 'F1 %.3f' % (2 * tp / (p.sum() + Y.sum())))
json.dump(out, open(HERE / ('det_eval_' + Path(weights).parent.parent.name + f'_{IMGSZ}.json'), 'w'))
