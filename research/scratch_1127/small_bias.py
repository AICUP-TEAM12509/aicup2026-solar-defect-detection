import sys
from pathlib import Path
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np, shapely
from aicup_solar.schema import samples_from_json
P={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/pipeline/oof-best.json').read_text(encoding='utf-8'))}
T={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))}
R=[]
for k,t in T.items():
    if k not in P or t.metadata['modality']!='IR': continue
    g=[i.polygon for i in t.instances]; p=[i.polygon for i in P[k].instances]
    if not g or not p: continue
    G=np.array(g,dtype=object); Pp=np.array(p,dtype=object)
    inter=shapely.area(shapely.intersection(G[:,None],Pp[None,:])); ga=shapely.area(G); pa=shapely.area(Pp)
    j=inter.argmax(1); b=inter[np.arange(len(g)),j]; iou=b/(ga+pa[j]-b)
    for i in range(len(g)):
        if iou[i]<.5: continue
        r=g[i].minimum_rotated_rectangle; c=np.array(r.exterior.coords)[:4]; e=np.linalg.norm(np.diff(np.vstack([c,c[:1]]),axis=0),axis=1)
        R.append((min(e),iou[i],pa[j[i]]/ga[i],b[i]/ga[i],b[i]/pa[j[i]]))
R=np.array(R)
for lo,hi in ((0,12),(12,16),(16,20),(20,30),(30,99)):
    q=(R[:,0]>=lo)&(R[:,0]<hi)
    print(f'short {lo}-{hi}: n {q.sum()} IoU {R[q,1].mean():.3f} pred/gt area {np.median(R[q,2]):.3f} gt-covered {R[q,3].mean():.3f} pred-inside {R[q,4].mean():.3f}')
