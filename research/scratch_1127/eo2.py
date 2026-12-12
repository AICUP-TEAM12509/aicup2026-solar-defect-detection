import json, glob, os, random, collections
import numpy as np, cv2
TRAIN='D:/aicup-solar/data/9_16_train_set/extracted/9_16_train_set/'
def imread(p): return cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
random.seed(3)
js=sorted(glob.glob(TRAIN+'train/EO/label/*.json')); random.shuffle(js)
tiles=[]; sizes=[]
for j in js:
    d=json.load(open(j,encoding='utf-8'))
    cr=[s for s in d['shapes'] if s['label']=='crack']
    for s in cr:
        p=np.array(s['points']); sizes.append((np.ptp(p[:,0]),np.ptp(p[:,1])))
    if cr and len(tiles)<6:
        img=imread(j.replace('label','image')[:-5]+'.jpg'); p=np.array(cr[0]['points'],np.float32)
        x0,y0=p.min(0).astype(int); x1,y1=p.max(0).astype(int); w=x1-x0
        a=max(0,x0-w); c=min(img.shape[1],x1+10)
        im=img[max(0,y0-10):y1+10,a:c]; s=420/im.shape[0]; im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)[:, :640]
        im=cv2.copyMakeBorder(im,0,0,0,640-im.shape[1],cv2.BORDER_CONSTANT); tiles.append(im)
sizes=np.array(sizes); print('crack bbox w/h median',np.median(sizes,0),'min',sizes.min(0),'max',sizes.max(0),'n',len(sizes))
cv2.imencode('.jpg',np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:6])]),[cv2.IMWRITE_JPEG_QUALITY,88])[1].tofile('viz/eo_crack_full.jpg')
