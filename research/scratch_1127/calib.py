"""Calibrate texture noise so recoloured training frames match test peak stats (c~19, s~8)."""
import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).parent; sys.path.insert(0,str(HERE))
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np, cv2
import raw_excess, pal_arc
NOISE=[(0,1),(3,1),(5,1),(4,2),(6,2),(8,2)]  # (sigma grey levels, blur radius)
def make(gray,fg,curve,sig,blur,seed):
    g=gray.astype(np.float32)
    if sig:
        n=np.random.default_rng(seed).normal(0,1,g.shape).astype(np.float32)
        if blur>1: n=cv2.GaussianBlur(n,(0,0),blur); n/=n.std()+1e-6
        g=g+sig*n
    g=np.clip(g,0,255).astype(np.uint8)
    col=np.clip(curve[g],0,255).astype(np.uint8); col[~fg]=0
    return cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg',cv2.cvtColor(col,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])[1],1),cv2.COLOR_BGR2RGB)
def work(a):
    j,uri,polys=a; cv2.setNumThreads(1)
    from aicup_solar.module_split import read_rgb
    from aicup_solar import ir_blob
    curve=np.load(HERE/'test_palette_curve.npy')
    rgb=read_rgb(uri); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); fg=rgb.max(2)>10
    out={}
    for sig,bl in NOISE:
        col=make(gray,fg,curve,sig,bl,j)
        out[f'{sig}_{bl}']=raw_excess.peaks(ir_blob.thermal_intensity(col),polys)
    return out
if __name__=='__main__':
    from aicup_solar.schema import samples_from_json
    S=[s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR' and s.instances]
    with ProcessPoolExecutor(10) as ex: res=list(ex.map(work,[(j,x.images['image'].uri,[i.polygon for i in x.instances]) for j,x in enumerate(S)],chunksize=4))
    y=[[i.label=='hotspot' for i in x.instances] for x in S]
    json.dump(dict(res=res,y=y),open(HERE/'calib.json','w'))
    Y=np.concatenate(y).astype(bool)
    for key in res[0]:
        cs=[];ss=[];Z=[]
        for r in res:
            p=np.array(r[key][0]); sm=np.array(r[key][1],bool)
            if len(p)>=6: c=np.median(p); s=1.4826*np.median(np.abs(p-c)); cs.append(c); ss.append(s)
            else: c,s=16.2,6.5
            Z.append(np.where(sm,-9,(p-c)/max(s,3.0)))
        Z=np.concatenate(Z); line=f'noise {key:5s} c {np.median(cs):5.1f} s {np.median(ss):4.1f} AP {pal_arc.ap(Y,Z):.3f}'
        for t in (8,6): p=Z>=t; line+=f' | z>={t} P {Y[p].mean():.2f} R {p[Y].mean():.2f} n {p.sum()}'
        print(line)
