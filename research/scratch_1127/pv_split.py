import sys, random
from pathlib import Path
sys.path.insert(0, 'C:/Users/李尼克/Desktop/testapp/aicup-solar/src')
import numpy as np, cv2, torch
from aicup_solar import module_split as ms

net = ms.SplitNet(pretrained=False)
st = torch.load('D:/aicup-solar/runs/wp7/split/IR-fold-1.pt', weights_only=True, map_location='cpu')
net.load_state_dict(st['model'] if 'model' in st else st); net = net.cuda().eval()
val = [Path(l.strip()) for l in open('D:/aicup-solar/runs/wp25/val.txt') if l.strip()]
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0); pick = random.sample(val, 6)
tiles = []
for f in pick:
    rgb = ms.read_rgb(str(f)); img = ms.working_image(rgb, 'IR')
    q = ms.split_modules(img, ms.predict_interior(net, img), 'IR')
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for quad, _ in q: cv2.polylines(vis, [np.round(quad).astype(np.int32)], True, (255, 255, 0), 1)
    lab = f.parent.parent / 'labels' / (f.stem + '.txt'); H, W = rgb.shape[:2]
    for l in (lab.read_text().splitlines() if lab.exists() else []):
        c, x, y, w, h = map(float, l.split()); cv2.rectangle(vis, (int((x-w/2)*W), int((y-h/2)*H)), (int((x+w/2)*W), int((y+h/2)*H)), (0, 255, 0), 1)
    cv2.putText(vis, f'{f.stem} n={len(q)}', (5, 20), 0, .6, (0, 0, 255), 2)
    tiles.append(vis)
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
