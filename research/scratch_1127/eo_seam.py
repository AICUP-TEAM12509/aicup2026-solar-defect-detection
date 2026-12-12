import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np, cv2
from shapely.geometry import Polygon
def seam(gray,q,axis):
    # sample the cut line and lines at 30% / 70% across, return |cut - mean(others)| / (std of others + 4)
    if axis==0: a0,a1,b0,b1=q[0],q[1],q[3],q[2]
    else: a0,a1,b0,b1=q[0],q[3],q[1],q[2]
    def line(t):
        p=a0+(a1-a0)*t; r=b0+(b1-b0)*t; s=np.linspace(0.1,0.9,40)[:,None]; pts=p+(r-p)*s
        v=cv2.remap(gray,pts[:,0:1].astype(np.float32),pts[:,1:2].astype(np.float32),cv2.INTER_LINEAR)
        return float(np.median(v))
    cut=max([line(.5+d) for d in (-.02,0,.02)],key=lambda x:x) ; cutmin=min(line(.5+d) for d in (-.02,0,.02))
    others=[line(t) for t in (.3,.35,.4,.6,.65,.7)]
    m=np.mean(others); s=np.std(others)+4
    return max(abs(cut-m),abs(cutmin-m))/s
def work(a):
    k,uri,preds=a; cv2.setNumThreads(1)
    from aicup_solar.module_split import read_rgb
    from aicup_solar.merge_split import split_merged, halves, aspect
    from aicup_solar.module_cls import module_quad
    from shapely import wkb
    polys=[wkb.loads(bytes.fromhex(h)) for h in preds]
    gray=cv2.cvtColor(read_rgb(uri),cv2.COLOR_RGB2GRAY).astype(np.float32)
    new,src=split_merged(polys,neighbours=0,min_modules=4)
    res=[]  # for each split source: seam score
    done=set()
    for k2,j in enumerate(src):
        if src.count(j)==2 and j not in done:
            done.add(j); h1,h2=new[k2],new[k2+1]
            q=np.asarray(module_quad(polys[j]),float)
            # find axis that reproduces halves
            ax=0 if np.allclose(np.array(h1.exterior.coords)[:4],halves(q,0)[0],atol=1e-6) else 1
            res.append((j,seam(gray,q,ax)))
    return k,res
if __name__=='__main__':
    from aicup_solar.schema import samples_from_json
    P={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/pipeline/oof-best.json').read_text(encoding='utf-8'))}
    T={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))}
    jobs=[(k,t.images['image'].uri,[i.polygon.wkb_hex for i in P[k].instances]) for k,t in T.items() if k in P and t.metadata['modality']=='EO']
    with ProcessPoolExecutor(10) as ex: out=dict(ex.map(work,jobs,chunksize=4))
    json.dump(out,open('eo_seam.json','w'))
    v=[s for r in out.values() for _,s in r]; print('splits',len(v),'seam quantiles',np.percentile(v,[10,25,50,75,90]).round(2))
