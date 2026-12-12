import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).parent; sys.path.insert(0,str(HERE))
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
import numpy as np, cv2
TE='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
def w(a):
    k,preds=a
    import eo_seam
    return eo_seam.work((k,'rgbfile:'+TE+k,preds))
if __name__=='__main__':
    c=json.load(open('D:/aicup-solar/runs/wp22/cache-gate-z6.json',encoding='utf-8'))
    S=[x for x in json.loads(c['samples'])['samples'] if '/EO/' in x['sample_id']]
    with ProcessPoolExecutor(10) as ex: out=dict(ex.map(w,[(x['sample_id'],[i['wkb'] for i in x['instances']]) for x in S]))
    json.dump(out,open(HERE/'eo_seam_test.json','w'))
    v=[s for r in out.values() for _,s in r]; print('test EO split candidates',len(v),'>=1.5:',sum(s>=1.5 for s in v))
    for k in ('test/EO/image/test_060.jpg',): print(k,out.get(k))
    from aicup_solar.schema import samples_from_json
