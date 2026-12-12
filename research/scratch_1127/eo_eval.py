import sys, json, numpy as np, cv2
sys.path.insert(0,'C:/Users/李尼克/Desktop/testapp/aicup-solar/src')
from pathlib import Path
from aicup_solar import eo_texture
from aicup_solar.schema import samples_from_json
ss=[s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='EO']
rows=[]
for s in ss:
    rgb=cv2.cvtColor(cv2.imdecode(np.fromfile(s.images['image'].uri.split('rgbfile:',1)[1],np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    hot=[i.polygon for i in s.instances if i.label=='crack']; P=[];L=[]
    for i in s.instances:
        if i.label=='solar_panel' and any(i.polygon.intersection(h).area>.5*min(i.polygon.area,h.area) for h in hot): continue
        P.append(i.polygon); L.append(i.label=='crack')
    f=eo_texture.module_features(rgb,P)
    for k in range(2):
        pass
    z0=eo_texture.robust_z(f[:,0]); z1=eo_texture.robust_z(f[:,1])
    for j in range(len(P)): rows.append((s.group_id,int(L[j]),float(z0[j]),float(z1[j]),float(f[j,0]),float(f[j,1]),len(P)))
json.dump(rows,open('D:/aicup-solar/runs/wp12/train-eo-texture-rows.json','w'))
g=np.array([r[0] for r in rows]); y=np.array([r[1] for r in rows]); n=np.array([r[6] for r in rows])
def ap(y,s):
    o=np.argsort(-s,kind='stable'); y=y[o]; h=np.cumsum(y); return (h[y==1]/(np.flatnonzero(y==1)+1)).mean() if y.any() else float('nan')
for name,col in (('z_med',2),('z_p75',3),('raw_med',4)):
    v=np.array([r[col] for r in rows]); print(name)
    for k in sorted(set(g))+['ALL']:
        m=(g==k) if k!='ALL' else np.ones(len(g),bool)
        if y[m].sum()==0 and k!='ALL': 
            print(' ',k,'mod',m.sum(),'fp z>=6:',(v[m]>=6).sum()); continue
        print(' ',k,'mod',m.sum(),'crack',y[m].sum(),'AP %.3f'%ap(y[m],v[m]),' '.join('t%d:%d/%d'%(t,((v[m]>=t)&(y[m]==1)).sum(),(v[m]>=t).sum()) for t in (4,6,8,12)))
print('n<6 modules',(n<6).sum(),'cracks',y[n<6].sum())
