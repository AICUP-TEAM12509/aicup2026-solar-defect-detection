import sys
from pathlib import Path
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np
from shapely.ops import unary_union
from aicup_solar.schema import samples_from_json
from aicup_solar.official_scoring import class_image
from aicup_solar.merge_split import split_merged, aspect
from aicup_solar.module_cls import module_quad
P={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/pipeline/oof-best.json').read_text(encoding='utf-8'))}
T={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))}
O=lambda x: type('o',(),{'polygon':x})()
data=[]
for k,t in T.items():
    if k not in P or t.metadata['modality']!='IR': continue
    p,_=split_merged([i.polygon for i in P[k].instances]); data.append(([i.polygon for i in t.instances],p))
def merge(p,lo,hi,gap,asp_tol):
    if len(p)<12: return p,0
    a=np.array([x.area for x in p]); med=np.median(a)
    asp=np.median([aspect(np.asarray(module_quad(x),float)) for x,ar in zip(p,a) if .7*med<ar<1.4*med])
    cand=[i for i in range(len(p)) if lo*med<=a[i]<=hi*med]; used=set(); out=[]; n=0
    for i in cand:
        if i in used: continue
        best=None
        for j in cand:
            if j<=i or j in used or p[i].distance(p[j])>gap: continue
            u=unary_union([p[i],p[j]]); r=u.minimum_rotated_rectangle
            if not (.8*med<=r.area<=1.25*med) or u.area/r.area<.9: continue
            e=abs(np.log(aspect(np.array(r.exterior.coords)[:4])/asp))
            if e<asp_tol and (best is None or e<best[0]): best=(e,j,r)
        if best: used|={i,best[1]}; out.append(best[2]); n+=1
    return [x for i,x in enumerate(p) if i not in used]+out, n
def score(rule):
    gt=pr=r=s=0.;N=0
    for g,p in data:
        q,n=rule(p); N+=n
        v=class_image([O(x) for x in g],[O(x) for x in q]); gt+=len(g); pr+=len(q); r+=v['recall'].sum(); s+=v['precision'].sum()
    R=r/gt;Pp=s/pr; return round(2*R*Pp/(R+Pp),4),N
print('none',score(lambda p:(p,0)),flush=True)
for lo,hi,gap,tol in [(.35,.65,1.5,.25),(.3,.7,2,.3),(.4,.6,1.5,.2),(.35,.65,3,.25)]:
    print(lo,hi,gap,tol,score(lambda p:merge(p,lo,hi,gap,tol)),flush=True)
