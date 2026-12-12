"""CPU-only blind test-colour statistics and synthetic direction validation.

No image/thumbnail export and no per-test-image result publication.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse,hashlib,json,platform,subprocess,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'))
import cv2,numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from aicup_solar import palette_audit as pa
from aicup_solar.schema import samples_from_json
from aicup_solar.compute import validate_spec

SPEC=REPO/'configs/experiments/linick-wp15-palette-audit.json'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(value,indent=1,allow_nan=False,default=convert),encoding='utf-8')


def read(sample):
    path=sample.images['image'].uri.split('rgbfile:',1)[-1]
    return cv2.cvtColor(cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)


def worker_a(sample):
    cv2.setNumThreads(1);rgb=read(sample)
    if not pa.colour_frame(rgb):return None
    _,meta,signature=pa.fit_curve(rgb)
    return meta,signature


def cluster(signatures):
    if len(signatures)<3:return dict(images=len(signatures),chosen_k=None)
    x=np.asarray(signatures);distance=np.empty((len(x),len(x)))
    for i in range(len(x)):
        distance[i]=np.minimum(np.sqrt(np.square(x-x[i]).mean((1,2))),np.sqrt(np.square(x[:,::-1]-x[i]).mean((1,2))))
    np.fill_diagonal(distance,0);table=[]
    for k in range(2,min(8,len(x)-1)+1):
        labels=AgglomerativeClustering(n_clusters=k,metric='precomputed',linkage='average').fit_predict(distance)
        table.append(dict(k=k,silhouette=float(silhouette_score(distance,labels,metric='precomputed')),sizes=sorted(np.bincount(labels).tolist(),reverse=True)))
    best=max(table,key=lambda row:(row['silhouette'],-row['k']))
    return dict(images=len(x),chosen_k=best['k'],sizes=best['sizes'],silhouette=best['silhouette'],sensitivity=table,limitation='Curve-shape clusters, not verified palette identities; image temperature ranges may truncate curves')


def phase_a(a,test,spec):
    started=time.perf_counter();rows=[];signatures=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for index,result in enumerate(pool.map(worker_a,test,chunksize=2)):
            if result is not None:
                meta,signature=result;rows.append(meta)
                if signature is not None:signatures.append(signature)
            if index%100==0:print(json.dumps(dict(phase='A',processed=index)),flush=True)
    threshold=spec['parameters']['monotonic_abs_curve_rho']
    monotonic=[bool(r['available'] and r['curve_luma_rho'] is not None and r['pixel_luma_rho'] is not None and abs(r['curve_luma_rho'])>=threshold and abs(r['pixel_luma_rho'])>=threshold) for r in rows]
    good=[r['geometry_good'] for r in rows]
    # Neither a poor fit nor low statistical rho is proof of temperature order.
    counters=dict(colour=len(rows),available=sum(r['available'] for r in rows),geometry_good=sum(good),monotonic=sum(monotonic),good_monotonic=sum(g and m for g,m in zip(good,monotonic)),good_nonmonotonic=sum(g and not m for g,m in zip(good,monotonic)))
    decision='reliably_monotonic' if rows and all(good) and all(monotonic) else 'reliable_nonmonotonic_present' if counters['good_nonmonotonic'] else 'uncertain_fit_quality_or_order'
    metrics={key:pa.describe([r.get(key) for r in rows]) for key in ['coverage','full_coverage','retained_mass','projection_rmse','endpoint_luminance_gap','curve_luma_rho','pixel_luma_rho']}
    result=dict(phase='A',ir_images=len(test),counts=counters,distributions=metrics,clusters=cluster(signatures),decision=decision,seconds=time.perf_counter()-started,hardware=platform.platform()+' CPU-only')
    dump(a.out/'a-summary.json',result);print(json.dumps(result),flush=True)


def chosen_images(train):
    output=[]
    for group in sorted({s.group_id for s in train}):
        own=sorted([s for s in train if s.group_id==group],key=lambda s:s.sample_id)
        indices=np.unique(np.linspace(0,len(own)-1,4,dtype=int))
        if len(indices)<4:raise ValueError('Insufficient training frames for disjoint direction calibration/evaluation')
        output.extend((own[int(i)],'calibration' if ordinal%2==0 else 'validation') for ordinal,i in enumerate(indices))
    return output


def worker_b(args):
    sample,split,palette,quality,fractions=args;cv2.setNumThreads(1)
    original=read(sample);gray=cv2.cvtColor(original,cv2.COLOR_RGB2GRAY);mask=original.max(2)>10
    bgr=cv2.applyColorMap(gray,getattr(cv2,palette));bgr[~mask]=0
    ok,jpeg=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,quality])
    if not ok:raise OSError('JPEG encode failed')
    rgb=cv2.cvtColor(cv2.imdecode(jpeg,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    field,meta,_=pa.fit_curve(rgb)
    if field is None:return dict(split=split,palette=palette,quality=quality,available=False,geometry_good=False)
    shared=mask&(rgb.max(2)>10);rho=float(spearmanr(gray[shared],field[shared]).statistic)
    tails={str(f):pa.tail_direction(field,rgb.max(2)>10,f)[0] for f in fractions}
    return dict(split=split,palette=palette,quality=quality,available=bool(np.isfinite(rho)),rho=rho if np.isfinite(rho) else None,geometry_good=meta['geometry_good'],tails=tails)


def phase_b(a,train,spec):
    start=time.perf_counter();images=chosen_images(train);p=spec['parameters'];palettes=sorted(n for n in dir(cv2) if n.startswith('COLORMAP_'))
    if len(palettes)!=22:raise ValueError(f'Expected22 OpenCV palettes, got {len(palettes)}; need coordinator decision')
    tasks=[(s,split,palette,q,p['tail_fractions']) for s,split in images for palette in palettes for q in p['jpeg_qualities']]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for index,result in enumerate(pool.map(worker_b,tasks,chunksize=2)):
            rows.append(result)
            if index%100==0:print(json.dumps(dict(phase='B',processed=index,total=len(tasks))),flush=True)
    calibration=[r for r in rows if r['split']=='calibration'];scores={}
    for fraction in p['tail_fractions']:
        scores[str(fraction)]=float(np.mean([np.mean([int(r['available'] and r['rho']*r['tails'][str(fraction)]>0) for r in calibration if r['palette']==name]) for name in palettes]))
    selected=max(p['tail_fractions'],key=lambda f:(scores[str(f)],-abs(f-.1)))
    result=[]
    for palette in palettes:
        own=[r for r in rows if r['split']=='validation' and r['palette']==palette];valid=[r for r in own if r['available']]
        bright=sum(r['rho']>0 for r in valid);tail=sum(r['rho']*r['tails'][str(selected)]>0 for r in valid)
        result.append(dict(palette=palette,trials=len(own),available=len(valid),geometry_good=sum(r['geometry_good'] for r in own),brightness_correct=int(bright),tail_correct=int(tail),brightness_accuracy=bright/len(own),tail_accuracy=tail/len(own),bright_abs_rho=pa.describe([abs(r['rho']) for r in valid])))
    summary=dict(phase='B',selected_tail_fraction=selected,calibration_macro_accuracy=scores,calibration_images=sum(split=='calibration' for _,split in images),validation_images=sum(split=='validation' for _,split in images),jpeg_qualities=p['jpeg_qualities'],palettes=result,seconds=time.perf_counter()-start,hardware=platform.platform()+' CPU-only',limitation='Representative group-balanced frames, not every training image; wrong geometry and direction are separately reported; failed fits count as incorrect in all-trial accuracy')
    dump(a.out/'b-summary.json',summary);print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pin','A','B']);p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'));p.add_argument('--out',type=Path,default=Path('D:/aicup-solar/runs/wp15'));p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.out.resolve().is_relative_to(REPO) or a.out.resolve().is_relative_to(Path('D:/aicup-solar/data')):p.error('Private output outside repo/data required')
    a.out.mkdir(parents=True,exist_ok=True)
    train=[s for s in samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR']
    test=[s for s in samples_from_json((a.root/'prepared/test.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR']
    pixels=hashlib.sha256()
    for s in train+test:pixels.update(bytes.fromhex(sha(s.images['image'].uri.split('rgbfile:',1)[-1])))
    split=hashlib.sha256(json.dumps([(s.sample_id,s.group_id,part) for s,part in chosen_images(train)],separators=(',',':')).encode()).hexdigest()
    deps=[Path(__file__),REPO/'src/aicup_solar/palette_audit.py',REPO/'src/aicup_solar/palette_manifold.py']
    identity=dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dataset_version='train-test-ir-pixels-sha256:'+pixels.hexdigest(),split_sha256=split,evaluator_version='palette-curve-stats-v1;Spearman',manifests={mode:sha(a.root/f'prepared/{mode}.json') for mode in ['train','test']},dependencies={str(f.relative_to(REPO)).replace('\\','/'):sha(f) for f in deps})
    spec=json.loads(SPEC.read_text())
    if a.action=='pin':
        if (a.out/'a-summary.json').exists() or (a.out/'b-summary.json').exists():raise FileExistsError('Existing experiment, choose new output')
        spec.update(git_commit=identity['code_commit'],dataset_version=identity['dataset_version']);validate_spec(spec);dump(SPEC,spec);identity['spec_sha256']=sha(SPEC);dump(a.out/'identity.json',identity);print(json.dumps(dict(pinned=identity['code_commit'])));return
    validate_spec(spec)
    if identity|dict(spec_sha256=sha(SPEC))!=json.loads((a.out/'identity.json').read_text()):raise ValueError('Source/data/spec changed since pin')
    destination=a.out/('a-summary.json' if a.action=='A' else 'b-summary.json')
    if destination.exists():raise FileExistsError('Phase already complete; do not overwrite')
    if a.action=='A':phase_a(a,test,spec)
    else:phase_b(a,train,spec)


if __name__=='__main__':main()
