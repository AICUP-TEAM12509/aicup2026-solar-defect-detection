"""Evaluate ir_blob variants on training IR GT modules: AP hotspot-vs-panel, per group, per cause."""
import sys, json, collections, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
REPO = Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0, str(REPO / 'src'))
import numpy as np, cv2

VARIANTS = {
    'base': dict(border=2, kernel=17, q=70),
    'b1': dict(border=1, kernel=17, q=70),
    'b0': dict(border=0, kernel=17, q=70),
    'k25': dict(border=2, kernel=25, q=70),
    'k31b1': dict(border=1, kernel=31, q=70),
    'q50': dict(border=2, kernel=17, q=50),
}


def scores(rgb, polygons, border, kernel, q):
    from aicup_solar import ir_blob
    from aicup_solar.module_cls import module_quad
    lum = ir_blob.thermal_intensity(rgb); n = len(polygons); w, h = ir_blob.GRID
    hats = np.zeros((n, h, w), np.float32); small = np.zeros(n, bool)
    for i, p in enumerate(polygons):
        crop, ls, ss = ir_blob._canonical(lum, module_quad(p)); small[i] = ss < 10
        c8 = np.clip(crop, 0, 255).astype(np.uint8); pad = kernel // 2 + 1
        bg = cv2.medianBlur(cv2.copyMakeBorder(c8, pad, pad, pad, pad, cv2.BORDER_REFLECT), kernel)[pad:-pad, pad:-pad]
        hats[i] = cv2.GaussianBlur(crop - bg.astype(np.float32), (3, 3), 0)
    inner = np.zeros((h, w), bool); inner[border:h - border or None, border:w - border or None] = True
    if n >= 6:
        st = np.concatenate([hats, hats[:, ::-1, ::-1]]); hats = np.clip(hats - np.percentile(st, q, axis=0), 0, None)
    peaks = np.where(inner, hats, 0).reshape(n, -1).max(1)
    if n >= 6:
        c = float(np.median(peaks)); s = 1.4826 * float(np.median(np.abs(peaks - c)))
    else:
        c, s = 16.2, 6.5
    return (peaks - c) / max(s, 3.0), small


def work(args):
    uri, polys, labels = args
    cv2.setNumThreads(1)
    from aicup_solar.module_split import read_rgb
    rgb = read_rgb(uri)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); fg = rgb.max(2) > 10
    col = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO); col[~fg] = 0
    col = cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1), cv2.COLOR_BGR2RGB)
    out = {}
    for name, v in VARIANTS.items():
        z, small = scores(rgb, polys, **v); zc, _ = scores(col, polys, **v)
        out[name] = (z.tolist(), zc.tolist(), small.tolist())
    return out


def ap(y, s):
    o = np.argsort(-s); y = y[o]; tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


if __name__ == '__main__':
    from aicup_solar.schema import samples_from_json
    from aicup_solar.causes import cause
    import csv
    root = Path('D:/aicup-solar/runs/wp7')
    samples = [s for s in samples_from_json((root / 'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality'] == 'IR' and s.instances]
    grp = {}
    for r in csv.DictReader(open('D:/aicup-solar/data/SolarDefectDataset_supplement/extracted/SolarDefectDataset_supplement/train_groups.csv', encoding='utf-8-sig')):
        grp[r[list(r)[0]]] = r
    print(list(grp.values())[0], samples[0].sample_id, samples[0].metadata)
    jobs = [(s.images['image'].uri, [i.polygon for i in s.instances], [i.label for i in s.instances]) for s in samples]
    with ProcessPoolExecutor(12) as ex: res = list(ex.map(work, jobs, chunksize=4))
    meta = []
    for s in samples:
        for i in s.instances:
            meta.append((s.sample_id, i.label, cause(i.label, i.text or '') if i.label == 'hotspot' else '-'))
    y = np.array([m[1] == 'hotspot' for m in meta])
    causes = np.array([m[2] for m in meta])
    json.dump(dict(meta=meta, res=res), open(sys.argv[1], 'w'))
    for name in VARIANTS:
        z = np.concatenate([r[name][0] for r in res]); zc = np.concatenate([r[name][1] for r in res]); sm = np.concatenate([r[name][2] for r in res]).astype(bool)
        z = np.where(sm, -9, z); zc = np.where(sm, -9, zc)
        line = f'{name:6s} AP grey {ap(y, z):.3f} inferno {ap(y, zc):.3f} | '
        for t in (8, 6):
            p = z >= t; line += f'z>={t}: P {y[p].mean():.3f} R {p[y].mean():.3f} n {p.sum()} | '
        line += ' '.join(f'{c}:{(z[causes == c] >= 6).mean():.2f}' for c in ['panel_break', 'internal', 'diode', 'cell_crack'])
        print(line)
