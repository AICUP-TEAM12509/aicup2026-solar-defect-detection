import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).parent; sys.path.insert(0,str(HERE))
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np, cv2
from shapely import wkb as W
TE='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
def peaks(inten, polygons):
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
    return np.where(inner,hats,0).reshape(n,-1).max(1).tolist(), small.tolist()
def wtrain(a):
    uri,polys=a; cv2.setNumThreads(1)
    from aicup_solar.module_split import read_rgb
    from aicup_solar import ir_blob
    curve=np.load(HERE/'test_palette_curve.npy')
    rgb=read_rgb(uri); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); fg=rgb.max(2)>10
    col=np.clip(curve[gray],0,255).astype(np.uint8); col[~fg]=0
    col=cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg',cv2.cvtColor(col,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])[1],1),cv2.COLOR_BGR2RGB)
    return peaks(ir_blob.thermal_intensity(col),polys)
def wtest(a):
    k,wkbs=a; cv2.setNumThreads(1)
    from aicup_solar import ir_blob
    rgb=cv2.cvtColor(cv2.imdecode(np.fromfile(TE+k,np.uint8),1),cv2.COLOR_BGR2RGB)
    return k, peaks(ir_blob.thermal_intensity(rgb),[W.loads(bytes.fromhex(x)) for x in wkbs])
if __name__=='__main__':
    from aicup_solar.schema import samples_from_json
    S=[s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR' and s.instances]
    c=json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json',encoding='utf-8'))
    s=json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json',encoding='utf-8'))
    samples={x['sample_id']:x for x in json.loads(c['samples'])['samples']}
    with ProcessPoolExecutor(10) as ex:
        tr=list(ex.map(wtrain,[(x.images['image'].uri,[i.polygon for i in x.instances]) for x in S],chunksize=4))
        te=list(ex.map(wtest,[(k,[p['wkb'] for p in samples[k]['instances']]) for k,v in s.items() if v['colour']]))
    json.dump(dict(train=tr,test=te,y=[[i.label=='hotspot' for i in x.instances] for x in S]),open(HERE/'raw_excess.json','w'))
