import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, cv2
from shapely import wkb as W
TE='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
def work(a):
    k,wkbs=a
    import pal_arc
    from aicup_solar import ir_blob
    cv2.setNumThreads(1)
    rgb=cv2.cvtColor(cv2.imdecode(np.fromfile(TE+k,np.uint8),1),cv2.COLOR_BGR2RGB)
    polys=[W.loads(bytes.fromhex(x)) for x in wkbs]
    return k, pal_arc.zscores(rgb.astype(np.float32).mean(2),polys), pal_arc.zscores(ir_blob.thermal_intensity(rgb),polys)
if __name__=='__main__':
    c=json.load(open('D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json',encoding='utf-8'))
    s=json.load(open('D:/aicup-solar/runs/wp12/test-blob-scores.json',encoding='utf-8'))
    samples={x['sample_id']:x for x in json.loads(c['samples'])['samples']}
    jobs=[(k,[p['wkb'] for p in samples[k]['instances']]) for k,v in s.items() if v['colour']]
    with ProcessPoolExecutor(10) as ex: res=list(ex.map(work,jobs))
    out={k:dict(zmean=zm[0],zlum=zl[0],small=zm[1]) for k,zm,zl in res}
    json.dump(out,open('test_zmean.json','w'))
    zm=np.concatenate([v['zmean'] for v in out.values()]); zl=np.concatenate([v['zlum'] for v in out.values()])
    zo=np.concatenate([s[k]['z'] for k in out]); sm=np.concatenate([v['small'] for v in out.values()]).astype(bool)
    print('replicate check corr', np.corrcoef(zl,zo)[0,1], 'max abs diff', np.abs(zl-zo).max())
    for t in (5,6,8,10,12,15):
        a=(zm>=t)&~sm; b=(zo>=6)&~sm
        print(f'zmean>={t}: n {a.sum()}  overlap with lum z6 {(a&b).sum()}  (lum z6 n {b.sum()})')
