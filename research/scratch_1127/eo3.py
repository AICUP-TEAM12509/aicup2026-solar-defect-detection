import sys, json, numpy as np, cv2
sys.path.insert(0,'C:/Users/李尼克/Desktop/testapp/aicup-solar/src')
from pathlib import Path
from aicup_solar.module_cls import module_quad
from aicup_solar.schema import samples_from_json
ss=[s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='EO']
W,H=384,256
k5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)); kh=np.ones((1,11),np.uint8); kv=np.ones((11,1),np.uint8)
def feat(gray,poly):
    q=np.asarray(module_quad(poly),np.float32)
    a=(np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2; b=(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2
    if a<b: q=np.roll(q,1,axis=0); a,b=b,a
    if b<120: return None
    c=cv2.warpPerspective(gray,cv2.getPerspectiveTransform(q,np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],np.float32)),(W,H),flags=cv2.INTER_AREA)[12:-12,12:-12]
    t=cv2.morphologyEx(c,cv2.MORPH_TOPHAT,k5).astype(np.float32)
    lines=np.maximum(cv2.morphologyEx(t,cv2.MORPH_OPEN,kh),cv2.morphologyEx(t,cv2.MORPH_OPEN,kv))
    s=t-lines; lev=np.median(c)+16
    return [(s>.08*lev).mean()*100,(s>.15*lev).mean()*100, s.mean()/lev*100]
rows=[]
for s in ss[::2]:
    if len(s.instances)>40: continue
    gray=cv2.imdecode(np.fromfile(s.images['image'].uri.split('rgbfile:',1)[1],np.uint8),cv2.IMREAD_GRAYSCALE)
    hot=[i.polygon for i in s.instances if i.label=='crack']
    fs=[]
    for i in s.instances:
        if i.label=='solar_panel' and any(i.polygon.intersection(h).area>.5*min(i.polygon.area,h.area) for h in hot): continue
        f=feat(gray,i.polygon)
        if f is not None: fs.append((i.label=='crack',f))
    if not fs: continue
    F=np.array([f for _,f in fs]); med=np.median(F,0)
    for (y,f) in fs: rows.append((s.group_id,int(y),*f,*(np.array(f)-med),len(fs)))
g=np.array([r[0] for r in rows]); y=np.array([r[1] for r in rows])
def ap(y,s):
    o=np.argsort(-s,kind='stable'); y=y[o]; h=np.cumsum(y); return (h[y==1]/(np.flatnonzero(y==1)+1)).mean() if y.any() else float('nan')
print('modules',len(rows),'cracks',y.sum(),'base rate %.3f'%y.mean())
for name,col in (('dens8',2),('dens15',3),('mean',4),('dens8-med',5),('dens15-med',6),('mean-med',7)):
    v=np.array([r[col] for r in rows])
    print(name,'ALL %.3f'%ap(y,v),' '.join('%s %.2f(base %.2f)'%(k,ap(y[g==k],v[g==k]),y[g==k].mean()) for k in ('G01','G04','G07')), 'crack median %.2f normal median %.2f p95 %.2f'%(np.median(v[y==1]),np.median(v[y==0]),np.percentile(v[y==0],95)))
