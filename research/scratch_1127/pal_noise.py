import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
REPO = Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0, str(REPO / 'src'))
import numpy as np, cv2
import pal_arc
SIG=[0,6,12]
def recol(gray,fg,curve,sig,seed):
    col=np.clip(curve[gray],0,255).astype(np.uint8); 
    if sig:
        ycc=cv2.cvtColor(col,cv2.COLOR_RGB2YCrCb).astype(np.float32); r=np.random.default_rng(seed)
        n=r.normal(0,sig,ycc.shape[:2]+(2,)).astype(np.float32); n=cv2.GaussianBlur(n,(3,3),0)*2
        ycc[...,1:]+=n; col=cv2.cvtColor(np.clip(ycc,0,255).astype(np.uint8),cv2.COLOR_YCrCb2RGB)
    col[~fg]=0
    return cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg',cv2.cvtColor(col,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])[1],1),cv2.COLOR_BGR2RGB)
def work(a):
    j,uri,polys=a
    from aicup_solar.module_split import read_rgb
    from aicup_solar import ir_blob
    cv2.setNumThreads(1); curve=np.load(Path(__file__).parent/'test_palette_curve.npy')
    rgb=read_rgb(uri); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); fg=rgb.max(2)>10
    out={}; stats={}
    for sig in SIG:
        col=recol(gray,fg,curve,sig,j)
        out[f's{sig}_lum']=pal_arc.zscores(ir_blob.thermal_intensity(col),polys)
        out[f's{sig}_mean']=pal_arc.zscores(col.astype(np.float32).mean(2),polys)
        f=col[fg].astype(np.float32); l=f@[.299,.587,.114]; m=(l>=236)&(l<248)
        stats[sig]=float(f[m,2].std()) if m.sum()>30 else None
    return out,stats
if __name__=='__main__':
    from aicup_solar.schema import samples_from_json
    root=Path('D:/aicup-solar/runs/wp7')
    samples=[s for s in samples_from_json((root/'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR' and s.instances]
    jobs=[(j,s.images['image'].uri,[i.polygon for i in s.instances]) for j,s in enumerate(samples)]
    with ProcessPoolExecutor(10) as ex: rr=list(ex.map(work,jobs,chunksize=4))
    res=[r[0] for r in rr]
    for sig in SIG: 
        v=[r[1][sig] for r in rr if r[1][sig] is not None]; print('sigma',sig,'B std in lum236 bin',np.mean(v) if v else None)
    y=np.array([i.label=='hotspot' for s in samples for i in s.instances])
    for name in res[0]:
        z=np.concatenate([r[name][0] for r in res]); sm=np.concatenate([r[name][1] for r in res]).astype(bool); z=np.where(sm,-9,z)
        line=f'{name:10s} AP {pal_arc.ap(y,z):.3f} | '
        for t in (8,6,5,4): p=z>=t; line+=f'z>={t} P {y[p].mean():.2f} R {p[y].mean():.2f} n {p.sum()} | '
        print(line)
