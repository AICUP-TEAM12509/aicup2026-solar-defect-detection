import json, sys, random, glob, os
import numpy as np, cv2
TEST='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'; TRAIN='D:/aicup-solar/data/9_16_train_set/extracted/9_16_train_set/'
def imread(p): return cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
def crop(img, pts, pad=.6, size=(300,300)):
    pts=np.array(pts,np.float32)
    if len(pts)==2: (x0,y0),(x1,y1)=pts; pts=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],np.float32)
    x0,y0=pts.min(0); x1,y1=pts.max(0); w,h=x1-x0,y1-y0
    a,b,c,d=int(max(0,x0-pad*w)),int(max(0,y0-pad*h)),int(min(img.shape[1],x1+pad*w)),int(min(img.shape[0],y1+pad*h))
    im=img[b:d,a:c].copy(); cv2.polylines(im,[(pts-[a,b]).astype(np.int32)],True,(0,255,0),1)
    return cv2.resize(im,size)
def sheet(tiles,name,cols=6):
    while len(tiles)%cols: tiles.append(np.zeros_like(tiles[0]))
    cv2.imencode('.jpg',np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]),[cv2.IMWRITE_JPEG_QUALITY,82])[1].tofile('viz/'+name)
random.seed(1)
js=sorted(glob.glob(TRAIN+'train/EO/label/*.json')); random.shuffle(js); t=[]
for j in js:
    d=json.load(open(j,encoding='utf-8'))
    cr=[s for s in d['shapes'] if s['label']=='crack']
    if not cr: continue
    img=imread(j.replace('label','image')[:-5]+'.jpg'); s=cr[0]; im=crop(img,s['points'])
    cv2.putText(im,os.path.basename(j)[6:10]+' n=%d'%len(d['shapes']),(4,14),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1); t.append(im)
    if len(t)==18: break
sheet(t,'eo_train_crack.jpg')
sub=json.load(open('C:/Users/李尼克/Desktop/testapp/aicup-solar/submissions/probe-both01.json',encoding='utf-8'))
ks=[(k,o) for k in sorted(sub) if '/EO/' in k for o in sub[k] if o['label']=='crack']; random.shuffle(ks); t=[]
for k,o in ks[:18]:
    im=crop(imread(TEST+k),o['points']); cv2.putText(im,os.path.basename(k)[5:8]+' n=%d'%len(sub[k]),(4,14),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1); t.append(im)
sheet(t,'eo_test_pred.jpg')
eo=sorted(k for k in sub if '/EO/' in k); random.shuffle(eo); t=[]
for k in eo[:8]:
    im=cv2.resize(imread(TEST+k),(480,270)); cv2.putText(im,os.path.basename(k)+' n=%d'%len(sub[k]),(4,14),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1); t.append(im)
sheet(t,'eo_test_full.jpg',cols=4)
