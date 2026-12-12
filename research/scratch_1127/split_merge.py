import sys, json
from pathlib import Path
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np, shapely
from shapely.geometry import Polygon
from aicup_solar.schema import samples_from_json
from aicup_solar.module_cls import module_quad
from aicup_solar.official_scoring import class_image

def aspect(q):
    a=(np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2; b=(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2
    return max(a,b)/max(min(a,b),1e-6)
def halves(q, axis):
    # axis 0: cut edges q0q1 and q3q2 at midpoints; axis 1: cut q0q3 and q1q2
    if axis==0:
        m1=(q[0]+q[1])/2; m2=(q[3]+q[2])/2; return [np.array([q[0],m1,m2,q[3]]),np.array([m1,q[1],q[2],m2])]
    m1=(q[0]+q[3])/2; m2=(q[1]+q[2])/2; return [np.array([q[0],q[1],m2,m1]),np.array([m1,m2,q[2],q[3]])]
def fix(polys, lo, hi):
    if len(polys)<4: return polys, 0
    areas=np.array([p.area for p in polys]); med=np.median(areas)
    quads=[np.asarray(module_quad(p),float) for p in polys]
    asp=np.median([aspect(q) for q,a in zip(quads,areas) if .7*med<a<1.4*med] or [1.7])
    out=[]; n=0
    for p,q,a in zip(polys,quads,areas):
        if lo*med<=a<=hi*med:
            cands=[halves(q,0),halves(q,1)]
            err=[sum(abs(np.log(aspect(h)/asp)) for h in c) for c in cands]
            c=cands[int(np.argmin(err))]
            if min(err)<abs(np.log(aspect(q)/asp))*2:  # halves fit the module shape
                out+= [Polygon(h) for h in c]; n+=1; continue
        out.append(p)
    return out, n

if __name__=='__main__':
    P={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/pipeline/oof-best.json').read_text(encoding='utf-8'))}
    T={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))}
    for lo,hi in [(1.9,2.6),(2.0,2.8),(1.8,3.0),(1.9,3.2)]:
        tot={m:dict(gt=0,pred=0,r=0.,s=0.,nfix=0) for m in ('EO','IR')}
        for k,t in T.items():
            if k not in P: continue
            m=t.metadata['modality']; g=[i.polygon for i in t.instances]; p=[i.polygon for i in P[k].instances]
            p,nf=fix(p,lo,hi) if lo<9 else (p,0)
            v=class_image([type('o',(),{'polygon':x})() for x in g],[type('o',(),{'polygon':x})() for x in p])
            d=tot[m]; d['gt']+=len(g); d['pred']+=len(p); d['r']+=v['recall'].sum(); d['s']+=v['precision'].sum(); d['nfix']+=nf
        line=f'lo {lo} hi {hi}: '
        for m,d in tot.items():
            R=d['r']/d['gt']; Pr=d['s']/d['pred']; line+=f"{m} F1 {2*R*Pr/(R+Pr):.4f} (R {R:.4f} P {Pr:.4f} fixed {d['nfix']}) "
        print(line, flush=True)
