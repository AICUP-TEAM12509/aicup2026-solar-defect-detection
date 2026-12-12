"""WP20 direct whole-image OBB detector, serial GPU execution, private artifacts."""
import argparse,gc,hashlib,json,math,os,subprocess,sys,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime,timezone
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'))
import cv2,numpy as np,torch,yaml
from shapely.geometry import Polygon
from aicup_solar import direct_detector as dd,provenance,module_cache,ir_blob
from aicup_solar.schema import samples_from_json,samples_to_json,Instance
from aicup_solar.relative_ir import recolour
from aicup_solar.gpu_guard import require_idle
from aicup_solar.official_scoring import evaluate
from aicup_solar.official_export import OfficialExporter
from aicup_solar.submission import export_submission
from aicup_solar.compute import validate_spec
SPEC=REPO/'configs/experiments/linick-wp20-direct-detector.json';TASK=REPO/'collaboration/tasks/linick-wp20-direct-detector.json'
LABEL={'IR':'hotspot','EO':'crack'};MODES=['gray','INFERNO','MAGMA','HOT']


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(p,v):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=1,allow_nan=False,default=convert),encoding='utf-8')


def read(s):
    path=s.images['image'].uri.split('rgbfile:',1)[-1];im=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise OSError('Image decode failed')
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)


def stats(v):
    v=np.asarray(v,float)
    return dict(n=len(v),mean=float(v.mean()),**dict(zip(['min','p05','p25','median','p75','p95','max'],np.percentile(v,[0,5,25,50,75,95,100]).tolist()))) if len(v) else dict(n=0)


def key(s):return hashlib.sha256(s.sample_id.encode()).hexdigest()[:24]


def source(a):
    train=samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8'));oof=samples_from_json((a.root/'pipeline/oof-best.json').read_text(encoding='utf-8'))
    if len(train)!=len(oof) or {s.sample_id for s in train}!={s.sample_id for s in oof}:raise ValueError('OOF coverage differs')
    lookup={s.sample_id:s for s in train}
    for s in oof:
        t=lookup[s.sample_id]
        if (s.images,s.size,s.group_id)!=(t.images,t.size,t.group_id):raise ValueError('OOF sources differ')
    return train,oof


def identity(a,train):
    digest=hashlib.sha256()
    for s in train:digest.update(bytes.fromhex(sha(s.images['image'].uri.split('rgbfile:',1)[-1])))
    folds=yaml.safe_load((REPO/'configs/official_split.yaml').read_text())['folds']
    split=hashlib.sha256(json.dumps(dict(folds=folds,ids=sorted((s.sample_id,s.group_id) for s in train)),sort_keys=True).encode()).hexdigest()
    files=[Path(__file__),REPO/'src/aicup_solar/direct_detector.py',REPO/'src/aicup_solar/relative_ir.py',REPO/'src/aicup_solar/module_cls.py',REPO/'src/aicup_solar/gpu_guard.py',REPO/'src/aicup_solar/official_scoring.py']
    return dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dataset_version='train-pixels-labels-sha256:'+hashlib.sha256((sha(a.root/'prepared/train.json')+digest.hexdigest()).encode()).hexdigest(),split_sha256=split,
        evaluator_version='official-soft-tiou-sha256:'+sha(REPO/'src/aicup_solar/official_scoring.py'),oof_geometry_sha=sha(a.root/'pipeline/oof-best.json'),dependencies={str(f.relative_to(REPO)).replace('\\','/'):sha(f) for f in files})


def export_one(args):
    s,out,pad=args;cv2.setNumThreads(1);m=s.metadata['modality'];label=LABEL[m];image=read(s);h,w=s.size
    points=[dd.minimum_obb(i.polygon)[0] for i in s.instances if i.label==label]
    directory=Path(out)/'dataset'/m
    content=''.join('0 '+' '.join(f'{v:.9f}' for v in dd.normalized_corners(q,s.size,pad).reshape(-1))+'\n' for q in points)
    if points and any(((q+pad)<0).any() or ((q+pad)>[w+2*pad,h+2*pad]).any() for q in points):raise ValueError('Padding insufficient for minimum rectangle')
    variants=[('',image)]
    if m=='IR':
        rng=np.random.default_rng([42,int(key(s)[:8],16)]);palette=['INFERNO','MAGMA','HOT','JET','GRAY'][int(rng.integers(5))]
        variants.append(('-palette',recolour(image,palette,int(rng.integers(60,96)))))
    for suffix,rgb in variants:
        stem=key(s)+suffix;padded=cv2.copyMakeBorder(rgb,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=0)
        target=directory/'images'/(stem+'.png');ok,encoded=cv2.imencode('.png',cv2.cvtColor(padded,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,2])
        if not ok:raise OSError('PNG export failed')
        encoded.tofile(target);(directory/'labels'/(stem+'.txt')).write_text(content,encoding='utf-8')
    return len(points)


def prepare(a,train):
    report={};pads={}
    for m,label in LABEL.items():
        values=[];overhang=0.;nimages=0
        for s in train:
            if s.metadata['modality']!=m:continue
            positive=False;h,w=s.size
            for obj in s.instances:
                if obj.label!=label:continue
                p,iou=dd.minimum_obb(obj.polygon);values.append(iou);positive=True
                overhang=max(overhang,float(-p[:,0].min()),float(-p[:,1].min()),float(p[:,0].max()-w),float(p[:,1].max()-h))
            nimages+=positive
        pads[m]=int(math.ceil(max(0,overhang)))+16;report[m]=dict(iou=stats(values),positive_images=nimages,total_images=sum(s.metadata['modality']==m for s in train),padding=pads[m])
        for name in ['images','labels']:(a.out/'dataset'/m/name).mkdir(parents=True,exist_ok=True)
    dump(a.out/'conversion.json',report);print(json.dumps(dict(stage='rectangle_conversion',report=report)),flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j,_ in enumerate(pool.map(export_one,[(s,str(a.out),pads[s.metadata['modality']]) for s in train],chunksize=3)):
            if j%200==0:print(json.dumps(dict(stage='export',images=j)),flush=True)
    folds=yaml.safe_load((REPO/'configs/official_split.yaml').read_text())['folds']
    for m in LABEL:
        folder=a.out/'dataset'/m
        for fold in [-1,0,1,2]:
            lists={part:[] for part in ['train','val']}
            for s in train:
                if s.metadata['modality']!=m:continue
                part='val' if fold>=0 and s.group_id in folds[fold] else 'train'
                lists[part].append(str(folder/'images'/(key(s)+'.png')))
                if m=='IR' and part=='train':lists[part].append(str(folder/'images'/(key(s)+'-palette.png')))
            if fold==-1:lists['val']=[str(folder/'images'/(key(s)+'.png')) for s in train if s.metadata['modality']==m]
            for part,paths in lists.items():(folder/f'{part}-fold{fold}.txt').write_text('\n'.join(paths)+'\n',encoding='utf-8')
            (folder/f'fold{fold}.yaml').write_text(yaml.safe_dump(dict(path=str(folder),train=str(folder/f'train-fold{fold}.txt'),val=str(folder/f'val-fold{fold}.txt'),names={0:LABEL[m]})),encoding='utf-8')
    dump(a.out/'prepared.json',dict(images=len(train),conversion=report))


def idle_wait():
    while True:
        try:return require_idle()
        except RuntimeError as e:
            print(json.dumps(dict(stage='waiting_gpu',reason=str(e),action='no process killed; wait for unload')),flush=True);time.sleep(30)


def initialize_yolo(a):
    os.environ['YOLO_CONFIG_DIR']=str(a.out/'ultralytics-config');os.environ['TORCH_HOME']='D:/aicup-solar/cache/torch'
    (a.out/'weights').mkdir(parents=True,exist_ok=True);os.chdir(a.out/'weights')
    import ultralytics
    if ultralytics.__version__!='8.4.214':raise ValueError('Ultralytics version differs')
    from ultralytics import settings
    settings.update({k:False for k in ['sync','clearml','comet','dvc','mlflow','raytune','tensorboard','wandb']})
    from ultralytics import YOLO
    torch.set_num_threads(4);cv2.setNumThreads(1)
    return YOLO


def train_model(a,m,fold,YOLO):
    run=a.out/'training'/f'wp20-{m}-fold{fold}-v1';last=run/'weights/last.pt';record=run/'complete.json'
    if record.exists():
        if json.loads(record.read_text())['sha256']!=sha(last):raise ValueError('Checkpoint SHA changed')
        return last
    if run.exists():raise FileExistsError('Incomplete run exists; do not overwrite weights: '+str(run))
    gc.collect();torch.cuda.empty_cache();idle_wait();p=json.loads(SPEC.read_text())['parameters'];start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    model=YOLO(str(a.out/'weights'/p['model']))
    model.train(data=str(a.out/'dataset'/m/f'fold{fold}.yaml'),epochs=p['epochs'],imgsz=p['imgsz'],batch=p['batch'],workers=p['workers'],device=0,seed=p['seed']+max(fold,0),
        project=str(a.out/'training'),name=run.name,exist_ok=False,plots=False,save=True,val=False,patience=0,amp=True,cache=False,close_mosaic=5,
        hsv_h=0 if m=='IR' else .015,hsv_s=0 if m=='IR' else .7,hsv_v=0 if m=='IR' else .4,flipud=.5,fliplr=.5)
    if not last.exists():raise FileNotFoundError('Training did not produce fixed last checkpoint')
    row=dict(modality=m,fold=fold,seconds=time.perf_counter()-start,sha256=sha(last),peak_vram_bytes=torch.cuda.max_memory_allocated(),checkpoint='last.pt fixed epochs')
    dump(record,row);del model;gc.collect();torch.cuda.empty_cache();print(json.dumps(dict(stage='trained',**row)),flush=True);return last


def predict_set(a,m,fold,samples,modes,YOLO):
    path=a.out/'predictions'/f'{m}-fold{fold}.json'
    if path.exists():return json.loads(path.read_text())
    idle_wait();weight=train_model(a,m,fold,YOLO);model=YOLO(str(weight));p=json.loads(SPEC.read_text())['parameters'];pad=json.loads((a.out/'conversion.json').read_text())[m]['padding'];output={mode:{} for mode in modes}
    categories={}
    for j,s in enumerate(samples):
        rgb=read(s)
        foreground=rgb.max(2)>10;spread=rgb.max(2).astype(int)-rgb.min(2).astype(int)
        categories[s.sample_id]='colour' if foreground.any() and float((spread[foreground]>10).mean())>.1 else 'gray'
        for mode in modes:
            view=rgb if mode=='gray' else recolour(rgb,mode,90);view=cv2.copyMakeBorder(view,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=0)
            result=model.predict(cv2.cvtColor(view,cv2.COLOR_RGB2BGR),device=0,imgsz=p['imgsz'],conf=p['cached_confidence'],iou=p['nms_iou'],max_det=p['max_det'],verbose=False,save=False,show=False)[0]
            output[mode][s.sample_id]=[]
            if result.obb is not None:
                for points,confidence in zip(result.obb.xyxyxyxy.cpu().numpy(),result.obb.conf.cpu().numpy()):
                    points=points-pad;poly=Polygon(points)
                    if not poly.is_valid or poly.area<=0:continue
                    output[mode][s.sample_id].append(dict(points=points.tolist(),confidence=float(confidence)))
        if j%100==0:print(json.dumps(dict(stage='predict',modality=m,fold=fold,images=j)),flush=True)
    dump(path,output);dump(path.with_suffix('.frame-categories.json'),categories);del model;gc.collect();torch.cuda.empty_cache();return output


def objects(records,label,threshold):return {sid:[Instance(Polygon(row['points']),label,confidence=row['confidence']) for row in rows if row['confidence']>=threshold] for sid,rows in records.items()}


def baseline(a,train,oof):
    result={'EO':{'gray':{}},'IR':{mode:{} for mode in MODES}};lookup={s.sample_id:s for s in train};current=a.root.parent/'wp14'
    old=json.loads((current/'identity.json').read_text())
    if old['geometry_sha']!=sha(a.root/'pipeline/oof-best.json'):raise ValueError('Cached current classifier geometry differs')
    ir=[s for s in oof if s.metadata['modality']=='IR'];offset=0
    cache={mode:np.zeros(sum(len(s.instances) for s in ir)) for mode in MODES}
    for k in range(3):
        with np.load(current/'models'/f'wp14-current-wp7-fold{k}-probabilities.npz') as saved:
            for mode in MODES:
                values=saved[mode];valid=np.isfinite(values);cache[mode][valid]=values[valid]
    for s in oof:
        m=s.metadata['modality'];label=LABEL[m]
        if m=='EO':
            probability=np.array([i.confidence if i.label=='crack' else 1-i.confidence for i in s.instances])
            result['EO']['gray'][s.sample_id]=[replace(i,label='crack',confidence=float(v)) for i,v in zip(s.instances,probability)]
        else:
            for mode in MODES:
                p=cache[mode][offset:offset+len(s.instances)];z=np.load(current/'banks'/('oof-'+mode)/'z.npy',mmap_mode='r')[offset:offset+len(s.instances)]
                result['IR'][mode][s.sample_id]=[replace(i,label='hotspot',confidence=float(max(v,.999 if heat>=8 else 0))) for i,v,heat in zip(s.instances,p,z)]
            offset+=len(s.instances)
    return result


def evaluate_oof(a,train,oof,YOLO):
    folds=yaml.safe_load((REPO/'configs/official_split.yaml').read_text())['folds'];all_predictions={m:{mode:{} for mode in (MODES if m=='IR' else ['gray'])} for m in LABEL};base=baseline(a,train,oof)
    for m in LABEL:
        for k in range(3):
            train_model(a,m,k,YOLO);samples=[s for s in train if s.metadata['modality']==m and s.group_id in folds[k]]
            pred=predict_set(a,m,k,samples,list(all_predictions[m]),YOLO)
            for mode,records in pred.items():all_predictions[m][mode].update(records)
    report={};thresholds=json.loads(SPEC.read_text())['parameters']['confidence_sensitivity']
    for m,label in LABEL.items():
        own=[s for s in train if s.metadata['modality']==m];truth={s.sample_id:[i for i in s.instances if i.label==label] for s in own};report[m]={}
        for mode,records in all_predictions[m].items():
            selected=objects(records,label,.25);reference={sid:[i for i in rows if i.confidence>=.1] for sid,rows in base[m][mode].items()}
            measured=evaluate(truth,selected)['per_class'][label];control=evaluate(truth,reference)['per_class'][label]
            row=dict(detector=measured,baseline=control,ap50_detector=dd.average_precision(truth,objects(records,label,.01)),ap50_baseline=dd.average_precision(truth,base[m][mode]),overlap=dd.overlap(selected,reference),confidence_sensitivity={},folds={})
            for threshold in thresholds:row['confidence_sensitivity'][str(threshold)]=evaluate(truth,objects(records,label,threshold))['per_class'][label]
            for k in range(3):
                keys=[s.sample_id for s in own if s.group_id in folds[k]];row['folds'][str(k)]=dict(detector=evaluate(truth,selected,subset=keys)['per_class'][label],baseline=evaluate(truth,reference,subset=keys)['per_class'][label])
            report[m][mode]=row
    eo=report['EO']['gray'];gate=eo['detector']['f1']-eo['baseline']['f1']>=.03 or eo['ap50_detector']-eo['ap50_baseline']>=.03
    native_colour={m:sum(value=='colour' for k in range(3) for value in json.loads((a.out/'predictions'/f'{m}-fold{k}.frame-categories.json').read_text()).values()) for m in LABEL}
    dump(a.out/'oof-summary.json',dict(results=report,eo_candidate_gate=gate,native_colour_images=native_colour,native_colour_note='IR colour modes are explicitly synthetic labelled validation, not measured test performance; native input categories separately counted'))
    print(json.dumps(dict(stage='oof_complete',eo_candidate_gate=gate,primary={m:report[m]['gray'] for m in report})),flush=True)
    return gate


def generate_candidates(a,YOLO,eo_gate):
    base_path=a.root/'submissions/cand-wp12-blob6/predictions.json';base=samples_from_json(base_path.read_text(encoding='utf-8'))
    cache_path=a.root.parent/'wp12/cache-blob6.json';cached,raw,sentences,config=module_cache.loads(cache_path.read_text(encoding='utf-8'));cache_lookup={s.sample_id:s for s in cached}
    output={};model_paths=[]
    for m in (['IR','EO'] if eo_gate else ['IR']):
        model_paths.append(train_model(a,m,-1,YOLO));test=[s for s in base if s.metadata['modality']==m]
        output[m]=objects(predict_set(a,m,-1,test,['gray'],YOLO)['gray'],LABEL[m],.25)
    kit=yaml.safe_load((REPO/'configs/official_paths.yaml').read_text())['kit'];summaries={}
    for m in output:
        for mode in ['A','B']:
            name=f'cand-wp20-{m.lower()}-obb-{mode.lower()}';folder=a.root/'submissions'/name
            if folder.exists():raise FileExistsError(folder)
            folder.mkdir();changed=[];label=LABEL[m]
            for s in base:
                if s.metadata['modality']!=m:changed.append(s);continue
                polygons=[i.polygon for i in cache_lookup[s.sample_id].instances];r=raw[s.sample_id]
                def reason(poly):
                    values=dd.ious([poly],polygons)[0] if polygons else []
                    if len(values) and max(values)>0:
                        causes=np.asarray(r['causes'][int(np.argmax(values))]);names=r['names']
                        for j in np.argsort(-causes,kind='stable'):
                            if (label,names[j]) in sentences:return sentences[(label,names[j])]
                    default='panel_break' if m=='IR' else 'conductive'
                    if (label,default) in sentences:return sentences[(label,default)]
                    return next(text for (category,_),text in sorted(sentences.items()) if category==label)
                changed.append(dd.merge_sample(s,output[m].get(s.sample_id,[]),label,mode,reason))
            artifacts=provenance.artifacts([base_path,cache_path,SPEC,*model_paths,a.out/'predictions'/f'{m}-fold-1.json'])
            changed=provenance.attach(changed,'wp20_direct_detector',dict(artifacts=artifacts,modality=m,mode=mode,confidence=.25,nms_iou=.5))
            exporter=OfficialExporter(kit);changed=exporter.project(changed);internal=folder/'predictions.json';internal.write_text(samples_to_json(changed),encoding='utf-8');path=folder/(name+'.json')
            export_submission(base,internal,exporter,path,config=dict(max_text_length=500,require_text=False,require_confidence=False,coordinate_tolerance=1000000),config_bytes=json.dumps(dict(model='wp20',modality=m,mode=mode)).encode(),repo=REPO,ledger=a.root/'pipeline/ledger.jsonl')
            summary=dict(objects=dict(Counter(i.label for s in changed for i in s.instances)),sha256=sha(path),checker=exporter.last_check,bytes=path.stat().st_size,base_sha256=sha(base_path),modality=m,mode=mode)
            dump(folder/'summary.json',summary);summaries[name]=summary;print(json.dumps(dict(stage='candidate',name=name,objects=summary['objects'],sha256=summary['sha256'])),flush=True)
    dump(a.out/'candidate-summary.json',summaries)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pin','prepare','run']);p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'));p.add_argument('--out',type=Path,default=Path('D:/aicup-solar/runs/wp20'));a=p.parse_args();a.root=a.root.resolve();a.out=a.out.resolve()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.out.is_relative_to(REPO) or a.out.is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('External private artifacts required')
    a.out.mkdir(parents=True,exist_ok=True);train,oof=source(a);current=identity(a,train);spec=json.loads(SPEC.read_text())
    if a.action=='pin':
        if (a.out/'identity.json').exists():raise FileExistsError('Use new output; do not overwrite pinned identity')
        spec.update(git_commit=current['code_commit'],dataset_version=current['dataset_version']);validate_spec(spec);dump(SPEC,spec);current['spec_sha256']=sha(SPEC);dump(a.out/'identity.json',current)
        task=json.loads(TASK.read_text());task.update(status='running',revision=task['revision']+1,updated_at=datetime.now(timezone.utc).isoformat(),validation={k:current[k] for k in ['dataset_version','split_sha256','evaluator_version']});dump(TASK,task);print(json.dumps(dict(pinned=current['code_commit'])));return
    validate_spec(spec)
    if current|dict(spec_sha256=sha(SPEC))!=json.loads((a.out/'identity.json').read_text()):raise ValueError('Inputs/code/spec changed since pin')
    if a.action=='prepare':
        if (a.out/'prepared.json').exists():raise FileExistsError('Preparation already complete')
        prepare(a,train);return
    YOLO=initialize_yolo(a);start=time.perf_counter();eo_gate=evaluate_oof(a,train,oof,YOLO);generate_candidates(a,YOLO,eo_gate)
    dump(a.out/'complete.json',dict(seconds=time.perf_counter()-start,eo_candidate_gate=eo_gate));print('WP20 complete: no upload',flush=True)


if __name__=='__main__':main()
