"""Palette arc-length intensity vs luminance on training IR frames recoloured with the test palette."""
import sys, json, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
REPO = Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0, str(REPO / 'src'))
import numpy as np, cv2
HERE = Path(__file__).parent

def build_curve():
    TE='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
    s=json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json',encoding='utf-8'))
    keys=[k for k,v in s.items() if v['colour']]
    px=[]
    for k in keys[::2]:
        rgb=cv2.cvtColor(cv2.imdecode(np.fromfile(TE+k,np.uint8),1),cv2.COLOR_BGR2RGB).reshape(-1,3)
        px.append(rgb[rgb.max(1)>20][::5])
    px=np.concatenate(px).astype(np.float32); lum=px@[.299,.587,.114]
    curve=np.zeros((256,3),np.float32); last=np.zeros(3,np.float32)
    for g in range(256):
        m=np.abs(lum-g)<1.5
        if m.sum()>50: last=np.median(px[m],0)
        curve[g]=last
    # monotone smooth
    curve=cv2.GaussianBlur(curve.reshape(256,1,3),(1,9),0).reshape(256,3)
    np.save(HERE/'test_palette_curve.npy',curve); return curve

def lut3d(curve):
    arc=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]); arc=arc/arc[-1]*255
    q=np.arange(0,256,4,dtype=np.float32)+2
    grid=np.stack(np.meshgrid(q,q,q,indexing='ij'),-1).reshape(-1,3)
    idx=np.empty(len(grid),np.int32)
    for i in range(0,len(grid),4096):
        d=((grid[i:i+4096,None,:]-curve[None])**2).sum(-1); idx[i:i+4096]=d.argmin(1)
    return arc[idx].reshape(64,64,64).astype(np.float32)

def arc_intensity(rgb, L):
    q=(rgb>>2).astype(np.intp); return L[q[...,0],q[...,1],q[...,2]]

def zscores(inten, polygons):
    from aicup_solar import ir_blob
    from aicup_solar.module_cls import module_quad
    n=len(polygons); w,h=ir_blob.GRID; hats=np.zeros((n,h,w),np.float32); small=np.zeros(n,bool)
    for i,p in enumerate(polygons):
        crop,ls,ss=ir_blob._canonical(inten,module_quad(p)); small[i]=ss<10
        c8=np.clip(crop,0,255).astype(np.uint8)
        bg=cv2.medianBlur(cv2.copyMakeBorder(c8,8,8,8,8,cv2.BORDER_REFLECT),17)[8:-8,8:-8]
        hats[i]=cv2.GaussianBlur(crop-bg.astype(np.float32),(3,3),0)
    inner=np.zeros((h,w),bool); inner[2:h-2,2:w-2]=True
    if n>=6:
        st=np.concatenate([hats,hats[:,::-1,::-1]]); hats=np.clip(hats-np.percentile(st,70,axis=0),0,None)
    peaks=np.where(inner,hats,0).reshape(n,-1).max(1)
    if n>=6: c=float(np.median(peaks)); s=1.4826*float(np.median(np.abs(peaks-c)))
    else: c,s=16.2,6.5
    return ((peaks-c)/max(s,3.0)).tolist(), small.tolist()

CURVE=L=None
def init():
    global CURVE,L
    cv2.setNumThreads(1); CURVE=np.load(HERE/'test_palette_curve.npy'); L=np.load(HERE/'lut3d.npy')

def work(a):
    uri,polys=a
    from aicup_solar.module_split import read_rgb
    from aicup_solar import ir_blob
    rgb=read_rgb(uri); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); fg=rgb.max(2)>10
    out={'grey_lum':zscores(ir_blob.thermal_intensity(rgb),polys)}
    for name,gain in (('pal',1.0),('palclip',1.25)):
        g=np.clip(gray.astype(np.float32)*gain,0,255).astype(np.uint8)
        col=np.clip(CURVE[g],0,255).astype(np.uint8); col[~fg]=0
        col=cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg',cv2.cvtColor(col,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])[1],1),cv2.COLOR_BGR2RGB)
        out[name+'_lum']=zscores(ir_blob.thermal_intensity(col),polys)
        out[name+'_arc']=zscores(arc_intensity(col,L),polys)
        out[name+'_mean']=zscores(col.astype(np.float32).mean(2),polys)
    return out

def ap(y,s):
    o=np.argsort(-s); y=y[o]; tp=np.cumsum(y); return float((tp/np.arange(1,len(y)+1)*y).sum()/max(y.sum(),1))

if __name__=='__main__':
    if not (HERE/'lut3d.npy').exists():
        c=build_curve(); np.save(HERE/'lut3d.npy',lut3d(c))
    from aicup_solar.schema import samples_from_json
    root=Path('D:/aicup-solar/runs/wp7')
    samples=[s for s in samples_from_json((root/'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR' and s.instances]
    grp={}
    for r in csv.DictReader(open('D:/aicup-solar/data/SolarDefectDataset_supplement/extracted/SolarDefectDataset_supplement/train_groups.csv',encoding='utf-8-sig')):
        vals=list(r.values()); grp[vals[0]]=r
    jobs=[(s.images['image'].uri,[i.polygon for i in s.instances]) for s in samples]
    with ProcessPoolExecutor(10,initializer=init) as ex: res=list(ex.map(work,jobs,chunksize=4))
    y=np.array([i.label=='hotspot' for s in samples for i in s.instances])
    gid=np.array([s.metadata.get('group','?') for s in samples for i in s.instances])
    json.dump(dict(res=res),open(HERE/'pal_arc.json','w'))
    for name in res[0]:
        z=np.concatenate([r[name][0] for r in res]); sm=np.concatenate([r[name][1] for r in res]).astype(bool); z=np.where(sm,-9,z)
        per={g:round(ap(y[gid==g],z[gid==g]),3) for g in sorted(set(gid)) if y[gid==g].sum()}
        line=f'{name:12s} AP {ap(y,z):.3f} groups {per} | '
        for t in (8,6,5): p=z>=t; line+=f'z>={t} P {y[p].mean():.2f} R {p[y].mean():.2f} n {p.sum()} | '
        print(line)
