import sys
from pathlib import Path
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np
from aicup_solar.schema import samples_from_json
from aicup_solar.official_scoring import class_image
from aicup_solar.merge_split import split_merged
P={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/pipeline/oof-best.json').read_text(encoding='utf-8'))}
T={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))}
O=lambda x: type('o',(),{'polygon':x})()
def short(p):
    c=np.array(p.minimum_rotated_rectangle.exterior.coords)[:4]; return np.linalg.norm(np.diff(np.vstack([c,c[:1]]),axis=0),axis=1).min()
data=[]
for k,t in T.items():
    if k not in P or t.metadata['modality']!='IR': continue
    p,_=split_merged([i.polygon for i in P[k].instances])
    data.append(([i.polygon for i in t.instances],p,[short(x) for x in p]))
def run(rule):
    gt=pr=r=s=0.
    for g,p,sh in data:
        q=[]
        for x,ss in zip(p,sh):
            d=rule(ss); y=x.buffer(d,join_style=2) if d else x
            q.append(y if (not y.is_empty and y.geom_type=='Polygon') else x)
        v=class_image([O(x) for x in g],[O(x) for x in q]); gt+=len(g); pr+=len(q); r+=v['recall'].sum(); s+=v['precision'].sum()
    R=r/gt; Pp=s/pr; return 2*R*Pp/(R+Pp)
rules={'none':lambda s:0,
 'tiny-.25':lambda s:-.25 if s<12 else 0,'tiny-.5':lambda s:-.5 if s<12 else 0,
 's16-.25':lambda s:-.25 if s<16 else 0,'s16-.5/.25':lambda s:-.5 if s<12 else (-.25 if s<16 else 0),
 'big+.25':lambda s:.25 if s>=30 else 0,
 'combo':lambda s:-.5 if s<12 else (-.25 if s<16 else (.25 if s>=30 else 0))}
for n,f in rules.items(): print(n, round(run(f),4), flush=True)
