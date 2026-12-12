import sys, json
from pathlib import Path
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np, shapely
from aicup_solar.schema import samples_from_json
P={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/pipeline/oof-best.json').read_text(encoding='utf-8'))}
T={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))}
rows=[]
for k,t in T.items():
    if k not in P: continue
    g=[i.polygon for i in t.instances]; p=[i.polygon for i in P[k].instances]
    if not g or not p: continue
    G=np.array(g,dtype=object); Pp=np.array(p,dtype=object)
    inter=shapely.area(shapely.intersection(G[:,None],Pp[None,:])); ga=shapely.area(G); pa=shapely.area(Pp)
    j=inter.argmax(1); best=inter[np.arange(len(g)),j]; iou=best/(ga+pa[j]-best)
    short=[min(np.linalg.norm(np.diff(np.array(x.minimum_rotated_rectangle.exterior.coords)[:3],axis=0),axis=1)) for x in g]
    for a,b,c,d in zip(iou,ga,short,best/ga): rows.append((t.metadata['modality'],a,b,c,d,best/pa[j] if False else 0))
mod=np.array([r[0] for r in rows]); iou=np.array([r[1] for r in rows]); short=np.array([r[3] for r in rows]); cov=np.array([r[4] for r in rows])
for m in ('EO','IR'):
    s=mod==m; print(m,'n',s.sum(),'mean IoU',iou[s].mean().round(4),'median',np.median(iou[s]).round(4),'frac<.5',(iou[s]<.5).mean().round(4),'frac<.8',(iou[s]<.8).mean().round(4))
    print('   loss share from IoU<.8:', ((1-iou[s])*(iou[s]<.8)).sum()/(1-iou[s]).sum())
    for lo,hi in ((0,20),(20,30),(30,45),(45,999)):
        q=s&(short>=lo)&(short<hi); 
        if q.sum(): print(f'   short {lo}-{hi}: n {q.sum()} meanIoU {iou[q].mean():.3f} gt-coverage {cov[q].mean():.3f}')
