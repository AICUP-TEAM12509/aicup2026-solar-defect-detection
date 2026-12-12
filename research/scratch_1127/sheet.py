import json, sys, random, glob, os
import numpy as np, cv2
out = sys.argv[1]
TEST = 'D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
TRAIN = 'D:/aicup-solar/data/9_16_train_set/extracted/9_16_train_set/'
def imread(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
def draw(img, objs, lab):
    img = img.copy()
    for o in objs:
        pts = np.array(o['points'], dtype=np.float32)
        if len(pts) == 2:
            (x0,y0),(x1,y1) = pts; pts = np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
        pts = pts.astype(np.int32)
        if o['label'] == lab:
            cv2.polylines(img, [pts], True, (0,255,0), 2)
    return img
def sheet(items, name, cols=4):
    tiles = []
    for title, img in items:
        img = cv2.resize(img, (480, 384))
        cv2.putText(img, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
        tiles.append(img)
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i+cols]) for i in range(0, len(tiles), cols)]
    cv2.imencode('.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(os.path.join(out, name))
random.seed(0)
sub = json.load(open('D:/aicup-solar/runs/wp7/submissions/cand-wp12-blob8/cand-wp12-blob8.json', encoding='utf-8'))
ir = sorted(k for k in sub if '/IR/' in k)
withhs = [k for k in ir if any(o['label']=='hotspot' for o in sub[k])]
nohs = [k for k in ir if k not in set(withhs)]
print(len(ir), len(withhs))
for nm, keys in (('test_pred_hot', random.sample(withhs, 12)), ('test_no_pred', random.sample(nohs, 12))):
    sheet([(os.path.basename(k)+' n=%d'%sum(o['label']=='hotspot' for o in sub[k]), draw(imread(TEST+k), sub[k], 'hotspot')) for k in keys], nm+'.jpg')
# train GT
sys.exit()
print(len(js), js[:2])
random.shuffle(js)
items=[]
for j in js:
    d = json.load(open(j, encoding='utf-8'))
    shapes = d.get('shapes', [])
    if not any(s['label']=='hotspot' for s in shapes): continue
    ip = None
    for ext in ('.jpg','.png','.jpeg'):
        for cand in (j[:-5]+ext, j.replace('label','image')[:-5]+ext, j.replace('/json/','/image/')[:-5]+ext):
            if os.path.exists(cand): ip=cand
    if ip is None:
        print('noimg', j, os.listdir(os.path.dirname(j))[:3]); break
    items.append((os.path.basename(j), draw(imread(ip), shapes, 'hotspot')))
    if len(items)==12: break
if items: sheet(items, 'train_gt_hot.jpg')
