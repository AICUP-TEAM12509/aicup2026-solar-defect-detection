import json, sys
import numpy as np, cv2
from shapely import wkb as W
TE='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
c=json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json',encoding='utf-8'))
o=json.load(open('test_zmean.json'))
samples={x['sample_id']:x for x in json.loads(c['samples'])['samples']}
keys=list(o)
for i in map(int,sys.argv[1:]):
    k=keys[i]; img=cv2.imdecode(np.fromfile(TE+k,np.uint8),1)
    big=cv2.resize(img,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    for p,zm,zl in zip(samples[k]['instances'],o[k]['zmean'],o[k]['zlum']):
        pts=(np.array(W.loads(bytes.fromhex(p['wkb'])).exterior.coords)*2).astype(np.int32)
        new=zm>=4 and zl<6; old=zl>=6 and zm<4
        col=(255,255,0) if new else ((0,0,255) if old else ((0,255,0) if zl>=6 else (90,90,90)))
        cv2.polylines(big,[pts],True,col,2 if (new or old) else 1)
        cx,cy=pts.mean(0).astype(int); cv2.putText(big,f'{zm:.0f}/{zl:.0f}',(cx-14,cy+4),0,.35,(255,255,255),1)
    cv2.imwrite(f'v2_{i}.png',big); print(i,k)
