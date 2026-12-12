import json, sys
import numpy as np, cv2
from shapely import wkb as W
TE='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
c=json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json',encoding='utf-8'))
s=json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json',encoding='utf-8'))
samples={x['sample_id']:x for x in json.loads(c['samples'])['samples']}
keys=[k for k,v in s.items() if v['colour']]
idx=[int(a) for a in sys.argv[1:]]
for i in idx:
    k=keys[i]; img=cv2.imdecode(np.fromfile(TE+k,np.uint8),1)
    big=cv2.resize(img,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    for p,z in zip(samples[k]['instances'],s[k]['z']):
        poly=W.loads(bytes.fromhex(p['wkb'])); pts=(np.array(poly.exterior.coords)*2).astype(np.int32)
        col=(0,255,0) if z>=6 else ((0,255,255) if z>=3 else (90,90,90))
        cv2.polylines(big,[pts],True,col,1)
        if z>=2: cx,cy=pts.mean(0).astype(int); cv2.putText(big,f'{z:.0f}',(cx-6,cy+4),0,.35,(255,255,255),1)
    cv2.imwrite(f'viz_{i}.png',big); print(i,k,img.shape,len(s[k]['z']),sum(z>=6 for z in s[k]['z']))
