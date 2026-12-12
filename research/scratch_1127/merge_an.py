import sys, json
from pathlib import Path
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np, shapely
from aicup_solar.schema import samples_from_json
P={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/pipeline/oof-best.json').read_text(encoding='utf-8'))}
T={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))}
out=[]
for k,t in T.items():
    if k not in P: continue
    g=[i.polygon for i in t.instances]; p=[i.polygon for i in P[k].instances]
    if not g or not p: continue
    G=np.array(g,dtype=object); Pp=np.array(p,dtype=object)
    inter=shapely.area(shapely.intersection(G[:,None],Pp[None,:])); ga=shapely.area(G); pa=shapely.area(Pp)
    med=np.median(pa)
    # per prediction: how many GT does it cover substantially
    for j in range(len(p)):
        ncov=int((inter[:,j]>0.3*ga).sum()); i=inter[:,j].argmax(); iou=inter[i,j]/(ga[i]+pa[j]-inter[i,j])
        out.append((t.metadata['modality'],ncov,pa[j]/med,iou,pa[j]/ga[i]))
    # GT with no good pred: covered by fraction of a pred (split)
m=np.array([o[0] for o in out]); n=np.array([o[1] for o in out]); r=np.array([o[2] for o in out]); iou=np.array([o[3] for o in out]); rg=np.array([o[4] for o in out])
for mo in ('EO','IR'):
    s=m==mo; bad=s&(iou<.5)
    print(mo,'preds',s.sum(),'iou<.5',bad.sum(),'of which cover>=2 GT',(bad&(n>=2)).sum(),'pred/gt area<.6 (split)',(bad&(rg<.6)).sum(),'>1.6',(bad&(rg>1.6)).sum())
    for lo,hi in ((1.6,2.4),(2.4,3.5)):
        q=s&(r>=lo)&(r<hi); print(f'   area/median {lo}-{hi}: n {q.sum()} share covering>=2 GT {(n[q]>=2).mean() if q.sum() else 0:.2f}')
    q=s&(r>=0.7)&(r<1.4); print('   normal-size preds covering>=2 GT', (n[q]>=2).sum())
