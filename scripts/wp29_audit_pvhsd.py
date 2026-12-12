"""WP29 serial local audit. Raw images/labels/detections stay outside Git."""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import Point
from aicup_solar import module_split as ms,ir_blob,pvhsd,detector_fusion as df
from aicup_solar.schema import samples_from_json
from wp12_blob_scores import is_colour

ROOT=Path('D:/aicup-solar/runs');UL=Path('D:/aicup-solar/weights/ultralytics')
MODELS={'full':ROOT/'wp25/y11s/weights/best.pt','masked':ROOT/'wp28/y11s-masked/weights/best.pt'}
SPLITTER=ROOT/'wp7/split/IR-fold-1.pt';BASE=ROOT/'wp22/cache-gate-z6.json';BLOB=ROOT/'wp12/test-blob-scores.json'
SCORES={'full':ROOT/'wp28/test-det-scores-y11s-fp.json','masked':ROOT/'wp28/test-det-scores-masked.json'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,value):
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(value,indent=1,allow_nan=False,default=convert),encoding='utf-8')
def paths(path):return [Path(x.strip()) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def pin(a):
    files=[*MODELS.values(),SPLITTER,BASE,BLOB,*SCORES.values(),ROOT/'wp28/test-det-scores-mean.json',ROOT/'wp27/pvhsd-val-modules.npz',ROOT/'wp28/pvhsd-val-modules.npz']
    files += [ROOT/wp/name for wp in ['wp25','wp28'] for name in ['train.txt','val.txt','pvhsd.yaml']]
    sources=[Path(__file__),REPO/'src/aicup_solar/pvhsd.py',REPO/'src/aicup_solar/detector_fusion.py',REPO/'scripts/wp27_pvhsd_module_eval.py',REPO/'scripts/wp28_pvhsd_masked.py',REPO/'scripts/wp28_mean_scores.py',REPO/'scripts/wp25_det_gate.py',REPO/'scripts/wp23_split_merged.py',REPO/'scripts/pipeline.py',REPO/'src/aicup_solar/module_cls.py',REPO/'src/aicup_solar/module_split.py']
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();spec=read(REPO/'configs/experiments/linick-wp29-audit-pvhsd.json');spec['git_commit']=commit
    from aicup_solar.compute import validate_spec
    validate_spec(spec);dump(REPO/'configs/experiments/linick-wp29-audit-pvhsd.json',spec)
    if (a.work/'identity.json').exists():raise FileExistsError('Existing identity')
    dump(a.work/'identity.json',dict(code_commit=commit,spec_sha256=sha(REPO/'configs/experiments/linick-wp29-audit-pvhsd.json'),inputs={str(p):sha(p) for p in files},sources={str(p.relative_to(REPO)):sha(p) for p in sources}))


def inventory(a):
    import torch,yaml
    from PIL import Image
    lists={(wp,key):paths(ROOT/wp/(key+'.txt')) for wp in ['wp25','wp28'] for key in ['train','val']}
    sequences={key:{p.stem.split('_')[0] for p in values} for key,values in lists.items()}
    basenames={key:{p.name for p in values} for key,values in lists.items()};held=basenames['wp25','val'];seqheld=sequences['wp25','val']
    report={};index={p.name:p for p in lists['wp25','train']+lists['wp25','val']}
    if len(index)!=4025:raise ValueError('Source names not unique')
    bad_labels=missing_labels=0;retained_not_subset=[];native_sizes={}
    for (wp,part),files in lists.items():
        sizes=Counter()
        for f in files:
            with Image.open(f) as im:w,h=im.size;sizes[f'{w}x{h}']+=1
            label=f.parent.parent/'labels'/(f.stem+'.txt')
            if not label.exists():missing_labels+=1;continue
            try:pvhsd.yolo_records(label.read_text().splitlines(),w,h)
            except ValueError:bad_labels+=1
            if wp=='wp28':
                source=index[f.name];original=source.parent.parent/'labels'/(source.stem+'.txt')
                if not set(label.read_text().splitlines())<={s.strip() for s in original.read_text().splitlines()}:retained_not_subset.append(f.name)
        native_sizes[f'{wp}-{part}']=dict(images=len(files),sequences=len(sequences[wp,part]),sizes=dict(sizes))
    checkpoints={}
    for name,weight in MODELS.items():
        checkpoint=torch.load(weight,weights_only=False,map_location='cpu');args=checkpoint['train_args'];data=yaml.safe_load(Path(args['data']).read_text(encoding='utf-8'))
        expected='wp25' if name=='full' else 'wp28'
        if Path(data['train']).resolve()!=(ROOT/expected/'train.txt').resolve() or Path(data['val']).resolve()!=(ROOT/expected/'val.txt').resolve():raise ValueError('Checkpoint data lists differ')
        checkpoints[name]=dict(weights_sha256=sha(weight),data_yaml_sha256=sha(Path(args['data'])),train_manifest_sha256=sha(Path(data['train'])),val_manifest_sha256=sha(Path(data['val'])),epochs=args['epochs'],fraction=args['fraction'],seed=args['seed'],patience=args['patience'],validation_used_for_best_selection=True)
        del checkpoint;gc.collect()
    report.update(lists=native_sizes,raw_sequence_overlap=len(sequences['wp25','train']&seqheld),masked_sequence_overlap=len(sequences['wp28','train']&sequences['wp28','val']),held600_in_raw_train=len(held&basenames['wp25','train']),held600_in_masked_train=len(held&basenames['wp28','train']),held_sequences_in_masked_train=len(seqheld&sequences['wp28','train']),masked_val_missing=len(held-basenames['wp28','val']),masked_val_extra=len(basenames['wp28','val']-held),masked_val_sequences_missing=len(seqheld-sequences['wp28','val']),invalid_label_files=bad_labels,missing_label_files=missing_labels,masked_labels_not_source_subset=len(retained_not_subset),checkpoints=checkpoints)
    raw=np.load(ROOT/'wp27/pvhsd-val-modules.npz');masked=np.load(ROOT/'wp28/pvhsd-val-modules.npz');differences={}
    for field in ['img','z','small','label','marea','y11s']:
        if raw[field].shape!=masked[field].shape:raise ValueError('Existing PV eval arrays have different shapes')
        differences[field]=float(np.max(abs(raw[field].astype(float)-masked[field].astype(float)))) if len(raw[field]) else 0.
    report['existing_eval_max_errors']=differences
    mean=df.mean_score_records(read(SCORES['full']),read(SCORES['masked']));stored=read(ROOT/'wp28/test-det-scores-mean.json')
    report['mean_records_equal']=mean==stored;report['mean_samples']=len(mean)
    original=read(BASE);replayed=read(a.work/'audit/repro-cache.json');samples=json.loads(original['samples'])['samples'];blob=read(BLOB)
    counts=Counter()
    for s in samples:
        sid=s['sample_id'];before=np.asarray(original['raw'][sid]['anomaly']);after=np.asarray(replayed['raw'][sid]['anomaly']);changed=before!=after
        if s['metadata']['modality']=='EO':
            if changed.any():raise ValueError('EO changed')
            continue
        if not blob[sid]['colour'] and changed.any():raise ValueError('Grey IR changed')
        if (changed&np.asarray(blob[sid]['small'])).any():raise ValueError('Small module changed')
        counts['probability_changes']+=int(changed.sum());counts['new_hotspots']+=int((changed&(before<.1)).sum())
        if df.geometry_digest(s['instances'])!=mean[sid]['geometry_sha256']:raise ValueError('Mean fingerprint not matching input cache')
    summary=read(ROOT/'wp7/submissions/audit-wp29-repro-mean02/summary.json')
    if summary['sha256']!='eb550c338e03250ac5710d26e0dc036396fa6273bdac6c297e6712aed7f093c7':raise ValueError('Replay SHA differs')
    report.update(changes=dict(counts),reproduction_sha256=summary['sha256'],objects=summary['objects'],checker_exit=summary['checker']['exit_code'])
    dump(a.work/'audit/inventory.json',report);print(json.dumps(report),flush=True)


def wait_gpu():
    from aicup_solar.gpu_guard import require_idle
    while True:
        try:return require_idle()
        except RuntimeError as exc:print(json.dumps(dict(stage='wait_gpu',reason=str(exc),no_process_stopped=True)),flush=True);time.sleep(30)


def infer(a):
    import torch
    from ultralytics import YOLO
    if Path.cwd().resolve()!=UL.resolve():raise ValueError('Run Ultralytics from weights/ultralytics cwd')
    wait_gpu();torch.set_num_threads(4);torch.manual_seed(0);cv2.setNumThreads(2);started=time.perf_counter()
    net=ms.SplitNet(pretrained=False);state=torch.load(SPLITTER,weights_only=True,map_location='cpu');net.load_state_dict(state['model'] if 'model' in state else state);del state;net=net.cuda().eval()
    models={name:YOLO(str(path)) for name,path in MODELS.items()};records=[];rec={k:[] for k in ['img','z','small','label','marea','y11s','masked']};coverage=Counter();sources=read(BASE);blob=read(BLOB);cached={name:read(path) for name,path in SCORES.items()}
    val=paths(ROOT/'wp25/val.txt');masked_val={p.name:p for p in paths(ROOT/'wp28/val.txt')};processed=set();test=[s for s in samples_from_json(sources['samples']) if s.metadata['modality']=='IR' and blob[s.sample_id]['colour']]
    for domain,items in [('pv',val),('test',test)]:
        for n,item in enumerate(items):
            if domain=='pv':
                rgb=pvhsd.normalise_ir_frame(ms.read_rgb(str(item)))
                if rgb is None:coverage['bad_aspect']+=1;continue
                label=item.parent.parent/'labels'/(item.stem+'.txt')
                boxes_gt=pvhsd.yolo_records(label.read_text().splitlines(),640,512);coverage['all_val_gt_spots']+=len(boxes_gt)
                polys=pvhsd.predict_modules(rgb,net)
                if len(polys)<2:coverage['skipped_frames']+=1;continue
                mask=pvhsd.modules_mask(rgb.shape[:2],polys);masked=rgb*mask[...,None];centers=[r['center'] for r in boxes_gt];labels=pvhsd.module_labels(polys,centers);key=str(item);processed.add(item.name)
                if item.name in masked_val:
                    image_path=masked_val[item.name];label_path=image_path.parent.parent/'labels'/(image_path.stem+'.txt')
                    expected=[r['line'] for r in boxes_gt if mask[min(int(r['center'][1]),511),min(int(r['center'][0]),639)]]
                    coverage['masked_val_label_mismatches']+=expected!=[s.strip() for s in label_path.read_text().splitlines() if s.strip()]
                coverage['processed_gt_spots']+=len(boxes_gt);coverage['spots_inside_inner90']+=sum(any(affinity.scale(p,.9,.9).contains(Point(*xy)) for p in polys) for xy in centers)
            else:
                rgb=ms.read_rgb(item.images['image'].uri);masked=rgb;polys=[obj.polygon for obj in item.instances];labels=None;boxes_gt=[];centers=[];key=item.sample_id
                if not is_colour(rgb):raise ValueError('Unexpected grey frame in colour audit')
            scores=ir_blob.module_scores(masked,polys) if domain=='pv' else blob[item.sample_id]
            row=dict(domain=domain,key=key,index=n,polygons=[p.wkb_hex for p in polys],label=labels,gt_boxes=[r['box'] for r in boxes_gt],gt_centers=centers,z=scores['z'],small=scores['small'],marea=[p.area for p in polys],models={})
            bgr=cv2.cvtColor(masked,cv2.COLOR_RGB2BGR)
            for name,model in models.items():
                result=model.predict(bgr,conf=.02,imgsz=640,device=0,verbose=False)[0]
                if result.orig_shape!=(512,640):raise ValueError('Detector returned non-original coordinates')
                boxes=result.boxes.xyxy.cpu().numpy();confidence=result.boxes.conf.cpu().numpy();score,distance,relative=pvhsd.winning_boundaries(polys,boxes,confidence)
                row['models'][name]=dict(score=score,distance_px=[float(x) if np.isfinite(x) else None for x in distance],relative_short=[float(x) if np.isfinite(x) else None for x in relative],boxes=boxes,confidence=confidence)
                if domain=='test' and not np.allclose(score,cached[name][item.sample_id]['det'],atol=1e-6,rtol=0):raise ValueError('Test score drift from pinned cache')
            records.append(row)
            if domain=='pv':
                for key2,value in [('img',[n]*len(polys)),('z',scores['z']),('small',scores['small']),('label',labels),('marea',row['marea']),('y11s',row['models']['full']['score']),('masked',row['models']['masked']['score'])]:rec[key2].extend(value)
            if n%100==0:print(json.dumps(dict(stage='infer',domain=domain,images=n,total=len(items),seconds=time.perf_counter()-started)),flush=True)
    np.savez(a.work/'pv-rebuilt.npz',**{k:np.array(v) for k,v in rec.items()});dump(a.work/'frames.json',records)
    coverage['masked_val_membership_difference']=len(processed^set(masked_val))
    dump(a.work/'audit/infer-summary.json',dict(seconds=time.perf_counter()-started,coverage=dict(coverage),pv_frames=sum(r['domain']=='pv' for r in records),test_frames=len(test),test_score_max_error_bound=1e-6,allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20))
    del models,net;gc.collect();torch.cuda.empty_cache()


def distribution(values):
    value=np.asarray(values,float);value=value[np.isfinite(value)]
    if not len(value):return dict(n=0)
    return dict(n=len(value),minimum=float(value.min()),quantiles={str(q):float(np.quantile(value,q/100)) for q in [5,25,50,75,95]},mean=float(value.mean()))


def boundary(a):
    from sklearn.metrics import average_precision_score
    rows=read(a.work/'frames.json');result={}
    for domain in ['pv','test']:
        own=[r for r in rows if r['domain']==domain];z=np.concatenate([r['z'] for r in own]);small=np.concatenate([r['small'] for r in own]);label=np.concatenate([r['label'] for r in own]) if domain=='pv' else None
        values={name:np.concatenate([r['models'][name]['score'] for r in own]) for name in MODELS};mean=(values['full']+values['masked'])/2
        px={name:np.concatenate([[np.nan if v is None else v for v in r['models'][name]['distance_px']] for r in own]) for name in MODELS};rel={name:np.concatenate([[np.nan if v is None else v for v in r['models'][name]['relative_short']] for r in own]) for name in MODELS}
        stronger=values['full']>=values['masked'];px['representative']=np.where(stronger,px['full'],px['masked']);rel['representative']=np.where(stronger,rel['full'],rel['masked'])
        valid=~small;fired=valid&(mean>=.2);slices={'fired':fired,'added_z<6':fired&(z<6)}
        if domain=='pv':slices.update(true_positive=fired&label,false_positive=fired&~label)
        table={}
        for subset,hit in slices.items():
            measurements={}
            for name in px:
                d=px[name][hit];r=rel[name][hit];ok=np.isfinite(d)&np.isfinite(r)
                measurements[name]=dict(distance_px=distribution(d),relative_short=distribution(r),within_1px=float((d[ok]<=1).mean()) if ok.any() else None,within_2px=float((d[ok]<=2).mean()) if ok.any() else None,relative_fractions={str(t):float((r[ok]<=t).mean()) if ok.any() else None for t in [.05,.1,.2]})
            table[subset]=dict(modules=int(hit.sum()),measurements=measurements)
        result[domain]=dict(images=len(own),modules=int(valid.sum()),fired=int(fired.sum()),firing_rate=float(fired.sum()/valid.sum()),subsets=table)
        if domain=='pv':result[domain]['ap']={name:float(average_precision_score(label[valid],score[valid])) for name,score in dict(z=z,full=values['full'],masked=values['masked'],mean=mean).items()}
    fresh=np.load(a.work/'pv-rebuilt.npz');old=np.load(ROOT/'wp28/pvhsd-val-modules.npz');checks={}
    for key in ['img','z','small','label','marea','y11s','masked']:
        if fresh[key].shape!=old[key].shape:raise ValueError(f'PV row shape changed: {key}')
        checks[key]=float(np.max(abs(fresh[key].astype(float)-old[key].astype(float)))) if len(fresh[key]) else 0.
    result['existing_eval_max_errors']=checks;dump(a.work/'boundary-report.json',result)
    print(json.dumps({key:{name:value for name,value in result[key].items() if name!='subsets'} for key in ['pv','test']}),flush=True)


def plots(a):
    from shapely import wkb
    rows=[r for r in read(a.work/'frames.json') if r['domain']=='pv'];order=sorted(rows,key=lambda r:hashlib.sha256(r['key'].encode()).hexdigest())
    selected=[r for r in order if any(r['label'])][:3]+[r for r in order if not any(r['label'])][:2]
    if len(selected)<5:
        selected += [r for r in order if r['key'] not in {s['key'] for s in selected}][:5-len(selected)]
    reports=[]
    for k,row in enumerate(selected,1):
        rgb=pvhsd.normalise_ir_frame(ms.read_rgb(row['key']));polys=[wkb.loads(bytes.fromhex(v)) for v in row['polygons']];mask=pvhsd.modules_mask(rgb.shape[:2],polys)
        original=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);masked=cv2.cvtColor(rgb*mask[...,None],cv2.COLOR_RGB2BGR)
        centers=row['gt_centers']
        if not np.array_equal(pvhsd.module_labels(polys,centers),row['label']):raise AssertionError('Overlay/module labels differ')
        for image in [original,masked]:
            for j,(poly,label) in enumerate(zip(polys,row['label'])):
                cv2.polylines(image,[np.rint(poly.exterior.coords).astype(np.int32)],True,(0,0,255) if label else (0,180,0),2 if label else 1)
                if label:cv2.putText(image,f'{j}:1',tuple(np.rint(poly.centroid.coords[0]).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
            for box in row['gt_boxes']:
                x0,y0,x1,y1=np.rint(box).astype(int);cv2.rectangle(image,(x0,y0),(x1,y1),(0,255,255),1);cv2.circle(image,((x0+x1)//2,(y0+y1)//2),2,(255,255,255),-1)
        path=a.work/'audit'/f'pv-val-{k:02}.png';cv2.imencode('.png',np.hstack([original,masked]))[1].tofile(path)
        cv2.imencode('.png',mask*255)[1].tofile(a.work/'audit'/f'pv-val-{k:02}-mask.png');reports.append(dict(source=row['key'],path=str(path),modules=len(polys),positive_modules=sum(row['label']),gt_boxes=len(row['gt_boxes'])))
    dump(a.work/'audit/plots.json',dict(selection='three positive and two all-negative kept PV frames by filename SHA, no test image inspection',frames=reports))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pin','inventory','infer','boundary','plots']);p.add_argument('--work',type=Path,default=ROOT/'wp29');a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.work.resolve().is_relative_to(REPO) or a.work.resolve().is_relative_to(Path('D:/aicup-solar/data')):p.error('Private output outside repo and original data required')
    a.work.mkdir(parents=True,exist_ok=True);(a.work/'audit').mkdir(exist_ok=True)
    if a.action=='infer':
        identity=read(a.work/'identity.json')
        if any(sha(path)!=digest for path,digest in identity['inputs'].items()) or any(sha(REPO/path)!=digest for path,digest in identity['sources'].items()):raise ValueError('Pinned inputs/source changed')
    {'pin':pin,'inventory':inventory,'infer':infer,'boundary':boundary,'plots':plots}[a.action](a)


if __name__=='__main__':main()
