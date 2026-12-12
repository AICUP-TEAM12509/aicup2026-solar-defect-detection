"""Aggregate group distributions and training-only perceptual hash distances."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import cv2,numpy as np,yaml
from PIL import Image
from aicup_solar.schema import samples_from_json
from aicup_solar.official_split import group_folds,statistics


def distribution(values):
    a=np.asarray(values)
    return dict(n=len(a),quantiles=dict(zip(['min','p10','median','p90','max'],map(float,np.quantile(a,[0,.1,.5,.9,1])))),
        fraction_le2=float(np.mean(a<=2)),fraction_le4=float(np.mean(a<=4)),fraction_le8=float(np.mean(a<=8))) if len(a) else None


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    start=time.perf_counter();samples=samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8'))
    config=yaml.safe_load(Path('configs/official_split.yaml').read_text())
    folds=group_folds(samples,config['folds'],config['required_validation_labels'])
    groups=sorted({s.group_id for s in samples});logo=group_folds(samples,[[g] for g in groups])
    report=dict(merged=[statistics(samples,f) for f in folds],logo=[statistics(samples,f) for f in logo],hash_distances={})
    hashes=[]
    for s in samples:
        path=s.images['image'].uri[8:]
        with Image.open(path) as image:small=np.asarray(image.convert('L').resize((32,32),Image.Resampling.LANCZOS),np.float32)
        low=cv2.dct(small)[:8,:8].ravel();bits=low>np.median(low[1:]);bits[0]=False
        hashes.append(sum(int(v)<<i for i,v in enumerate(bits)))
    hashes=np.array(hashes,np.uint64)
    for group in groups:
        report['hash_distances'][group]={}
        for modality in ['EO','IR']:
            indices=[i for i,s in enumerate(samples) if s.group_id==group and s.metadata['modality']==modality]
            h=hashes[indices];distance=np.bitwise_count(h[:,None]^h[None,:]).astype(np.int16);np.fill_diagonal(distance,65)
            adjacency=[int(h[i]^h[i+1]).bit_count() for i in range(len(h)-1)]
            report['hash_distances'][group][modality]=dict(lexical_adjacency=distribution(adjacency),nearest_within_group=distribution(distance.min(axis=1)))
    report['seconds']=time.perf_counter()-start
    report['ordering_caveat']='Anonymous filenames have no guaranteed temporal order; lexical adjacency is not temporal adjacency.'
    np.savez_compressed(a.root/'training-phash.npz',ids=np.array([s.sample_id for s in samples]),hashes=hashes)
    (a.root/'split-analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
