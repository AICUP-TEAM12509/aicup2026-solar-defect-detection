"""PV-HSD (same camera/palette as test colour frames) module-level validation set.
Split modules with our IR splitter, keep plausible quads, black out the rest (like test),
score each module with blob z and detectors; label = any GT spot centre inside module*0.9."""
import sys, json
from pathlib import Path
sys.path.insert(0, 'C:/Users/李尼克/Desktop/testapp/aicup-solar/src')
import numpy as np, cv2, torch
from shapely.geometry import Polygon, Point
from shapely import affinity
from aicup_solar import module_split as ms
from aicup_solar.ir_blob import module_scores
from aicup_solar.detector_fusion import associate_boxes
from ultralytics import YOLO

def main():
    out = Path(sys.argv[1]); lst = sys.argv[2] if len(sys.argv) > 2 else 'D:/aicup-solar/runs/wp25/val.txt'
    net = ms.SplitNet(pretrained=False)
    st = torch.load('D:/aicup-solar/runs/wp7/split/IR-fold-1.pt', weights_only=True, map_location='cpu')
    net.load_state_dict(st['model'] if 'model' in st else st); net = net.cuda().eval()
    dets = {k: YOLO(f'D:/aicup-solar/runs/wp25/{k}/weights/best.pt') for k in ('y11s', 'y26m')}
    files = [Path(l.strip()) for l in open(lst) if l.strip()]
    rec = {k: [] for k in ('img', 'z', 'area', 'small', 'y11s', 'y26m', 'label', 'marea', 'cnt11s')}
    gt_total = gt_cov = 0
    for n, f in enumerate(files):
        rgb = ms.read_rgb(str(f)); H, W = rgb.shape[:2]
        img = ms.working_image(rgb, 'IR')
        q = [quad for quad, _ in ms.split_modules(img, ms.predict_interior(net, img), 'IR')]
        polys = [Polygon(x) for x in q]
        ok = [p.is_valid and p.area > 0 for p in polys]
        areas = np.array([p.area for p, o in zip(polys, ok) if o])
        if len(areas) == 0: continue
        med = np.median(areas)
        keep = [i for i, (p, o) in enumerate(zip(polys, ok)) if o and .3 * med <= p.area <= 3 * med
                and p.area / p.minimum_rotated_rectangle.area > .85]
        if len(keep) < 2: continue
        polys = [polys[i] for i in keep]
        mask = np.zeros((H, W), np.uint8)
        for p in polys: cv2.fillPoly(mask, [np.round(np.asarray(p.exterior.coords)).astype(np.int32)], 1)
        m = rgb * mask[..., None]
        s = module_scores(m, polys)
        bgr = np.ascontiguousarray(cv2.cvtColor(m, cv2.COLOR_RGB2BGR))
        d = {}
        for k, mod in dets.items():
            r = mod.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0)[0]
            d[k] = associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
        lab = f.parent.parent / 'labels' / (f.stem + '.txt')
        cs = []
        for l in (lab.read_text().splitlines() if lab.exists() else []):
            c, x, y, w, h = map(float, l.split()); cs.append(Point(x * W, y * H))
        inner = [affinity.scale(p, .9, .9) for p in polys]
        label = [any(ip.contains(c) for c in cs) for ip in inner]
        gt_total += len(cs); gt_cov += sum(any(ip.contains(c) for ip in inner) for c in cs)
        for j in range(len(polys)):
            rec['img'].append(n); rec['z'].append(float(s['z'][j])); rec['area'].append(float(s['area'][j]))
            rec['small'].append(bool(s['small'][j])); rec['y11s'].append(float(d['y11s'][0][j])); rec['y26m'].append(float(d['y26m'][0][j]))
            rec['cnt11s'].append(int(d['y11s'][1][j])); rec['label'].append(bool(label[j])); rec['marea'].append(polys[j].area)
        if n % 100 == 0: print(n, len(rec['img']), flush=True)
    np.savez(out, **{k: np.array(v) for k, v in rec.items()})
    print(json.dumps(dict(images=len(files), modules=len(rec['img']), pos=int(sum(rec['label'])), gt_spots=gt_total, spots_in_kept_modules=gt_cov)))

if __name__ == '__main__':
    main()
