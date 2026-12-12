import sys, json
from pathlib import Path
REPO = Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'scripts'))
import numpy as np, cv2, torch
from shapely.geometry import Polygon
from aicup_solar.schema import samples_from_json
from aicup_solar import module_split as ms
from aicup_solar.direct_detector import ious

root = Path('D:/aicup-solar/runs/wp7')
state = torch.load(root / 'split/IR-fold-1.pt', weights_only=True, map_location='cpu')
net = ms.SplitNet(pretrained=False); net.load_state_dict(state['model'] if 'model' in state else state); net = net.cuda().eval()
samples = [s for s in samples_from_json((root / 'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality'] == 'IR' and s.instances]
rng = np.random.default_rng(0); pick = rng.choice(len(samples), 120, replace=False)

def recolour(rgb, cmap):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); fg = rgb.max(2) > 10
    c = cv2.applyColorMap(gray, cmap); c[~fg] = 0
    return cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1), cv2.COLOR_BGR2RGB)

modes = {'grey': None, 'INFERNO': cv2.COLORMAP_INFERNO, 'HOT': cv2.COLORMAP_HOT, 'MAGMA': cv2.COLORMAP_MAGMA, 'IRON~PLASMA': cv2.COLORMAP_PLASMA}
stats = {m: dict(gt=0, pred=0, m5=0, iou=0.) for m in modes}
with torch.no_grad():
    for k in pick:
        s = samples[k]; rgb = ms.read_rgb(s.images['image'].uri); gt = [i.polygon for i in s.instances]
        for m, c in modes.items():
            img = rgb if c is None else recolour(rgb, c)
            w = ms.working_image(img, 'IR')
            quads = ms.split_modules(w, ms.predict_interior(net, w), 'IR')
            pr = [Polygon(q) for q, _ in quads]
            M = ious(gt, pr) if pr else np.zeros((len(gt), 0))
            best = M.max(1) if M.shape[1] else np.zeros(len(gt))
            st = stats[m]; st['gt'] += len(gt); st['pred'] += len(pr); st['m5'] += int((best >= .5).sum()); st['iou'] += float(best.sum())
for m, st in stats.items():
    print(f"{m:12s} gt {st['gt']} pred {st['pred']} recall@.5 {st['m5']/st['gt']:.3f} meanIoU {st['iou']/st['gt']:.3f}")
