import sys, numpy as np, cv2
sys.path.insert(0,'C:/Users/李尼克/Desktop/testapp/aicup-solar/src')
from pathlib import Path
from aicup_solar import ir_blob
from aicup_solar.schema import samples_from_json
ss=[s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='EO']
G=[];Y=[];Z=[]
for s in ss[::2]:
    rgb=cv2.cvtColor(cv2.imdecode(np.fromfile(s.images['image'].uri.split('rgbfile:',1)[1],np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    hot=[i.polygon for i in s.instances if i.label=='crack']; P=[];L=[]
    for i in s.instances:
        if i.label=='solar_panel' and any(i.polygon.intersection(h).area>.5*min(i.polygon.area,h.area) for h in hot): continue
        P.append(i.polygon); L.append(i.label=='crack')
    z=ir_blob.module_scores(rgb,P)['z']; G+=[s.group_id]*len(P); Y+=L; Z+=list(z)
G=np.array(G);Y=np.array(Y).astype(int);Z=np.array(Z)
def ap(y,s):
    o=np.argsort(-s,kind='stable'); y=y[o]; h=np.cumsum(y); return (h[y==1]/(np.flatnonzero(y==1)+1)).mean() if y.any() else float('nan')
for k in ('G01','G04','G07'):
    m=G==k; print(k,'cracks',Y[m].sum(),'base %.3f'%Y[m].mean(),'AP %.3f'%ap(Y[m],Z[m]),' '.join('z%d:%d/%d'%(t,((Z[m]>=t)&(Y[m]==1)).sum(),(Z[m]>=t).sum()) for t in (6,8,12,16)))
print('ALL false at z>=8:',((Z>=8)&(Y==0)).sum(),'of',len(Z))
