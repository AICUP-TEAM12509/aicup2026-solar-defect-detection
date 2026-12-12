import sys, json
from pathlib import Path
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np, shapely
from aicup_solar.schema import samples_from_json
from aicup_solar.official_scoring import class_image
from aicup_solar.merge_split import split_merged
P={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/pipeline/oof-best.json').read_text(encoding='utf-8'))}
T={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))}
S=json.load(open('eo_seam.json'))
O=lambda x: type('o',(),{'polygon':x})()
good=[];bad=[]
cache={}
for k,res in S.items():
    g=[i.polygon for i in T[k].instances]; p=[i.polygon for i in P[k].instances]
    new,src=split_merged(p,neighbours=0,min_modules=4); cache[k]=(g,p,new,src)
    G=np.array(g,dtype=object)
    for j,s in res:
        hs=[new[i] for i,x in enumerate(src) if x==j]
        ok=all((lambda inter: (inter/(shapely.area(G)+h.area-inter)).max()>.7)(shapely.area(shapely.intersection(G,h))) for h in hs)
        (good if ok else bad).append(s)
print('good',len(good),np.percentile(good,[10,25,50]).round(2),'bad',len(bad),np.percentile(bad,[50,75,90]).round(2) if bad else '')
for t in (0,1.5,2,2.5,3,3.5):
    gt=pr=r=sm=0.;n=0
    for k,t_ in T.items():
        if k not in P or t_.metadata['modality']!='EO': continue
        if k in cache:
            g,p,new,src=cache[k]; acc={j for j,s in S[k] if s>=t}
            q=[]; 
            for j,x in enumerate(p):
                if j in acc: q+=[new[i] for i,y in enumerate(src) if y==j]; n+=1
                else: q.append(x)
        else: g=[i.polygon for i in t_.instances]; q=[i.polygon for i in P[k].instances]
        v=class_image([O(x) for x in g],[O(x) for x in q]); gt+=len(g); pr+=len(q); r+=v['recall'].sum(); sm+=v['precision'].sum()
    R=r/gt;Pp=sm/pr; print('seam>=',t,'splits',n,'EO F1',round(2*R*Pp/(R+Pp),4))
