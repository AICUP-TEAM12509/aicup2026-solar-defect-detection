"""CPU local execution of the shared compute spec; no mock/gateway evidence."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse,hashlib,json,platform,subprocess,sys,time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'))
import cv2,numpy as np
from aicup_solar import blob_recall as br,ir_blob,provenance
from aicup_solar.schema import samples_from_json,Instance
from aicup_solar.official_scoring import evaluate as official_evaluate
from aicup_solar.module_split import read_rgb
from aicup_solar.compute import validate_spec

TASK='linick-wp13-ir-blob-recall'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    def convert(v):return v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))
    Path(path).write_text(json.dumps(value,default=convert,allow_nan=False,indent=1),encoding='utf-8')


def worker(args):
    sample,gt=args;cv2.setNumThreads(1)
    hot=[i.polygon for i in sample.instances if i.label=='hotspot'] if gt else []
    indices=[j for j,i in enumerate(sample.instances) if not(gt and i.label=='solar_panel' and any(i.polygon.intersection(h).area>.5*min(i.polygon.area,h.area) for h in hot))]
    kept=[sample.instances[j] for j in indices]
    rgb=read_rgb(sample.images['image'].uri);gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);foreground=rgb.max(2)>10;result={}
    for mode in (['gray','INFERNO','MAGMA','HOT'] if gt else ['gray']):
        if mode=='gray':image=rgb
        else:
            colour=cv2.applyColorMap(gray,getattr(cv2,'COLORMAP_'+mode));colour[~foreground]=0
            ok,encoded=cv2.imencode('.jpg',colour,[cv2.IMWRITE_JPEG_QUALITY,90])
            if not ok:raise OSError('JPEG encoding failed')
            image=cv2.cvtColor(cv2.imdecode(encoded,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        features=br.extract(image,[i.polygon for i in kept]) if kept else None
        if not gt and not kept:continue
        result[mode]=dict(sample_id=sample.sample_id,group=sample.group_id,y=np.array([i.label=='hotspot' for i in kept]),instance_indices=indices,features=features)
    return result


def extract_all(samples,gt,path,workers):
    if path.exists():
        result=json.loads(path.read_text())
        for mode,records in result.items():
            for r in records:
                r['y']=np.asarray(r['y'],bool)
                for k,v in r['features']['peaks'].items():r['features']['peaks'][k]=np.asarray(v,float)
                r['features']['temp']=np.asarray(r['features']['temp'],np.float32)
        return result
    result={m:[] for m in ['gray','INFERNO','MAGMA','HOT']}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index,value in enumerate(pool.map(worker,[(s,gt) for s in samples],chunksize=4)):
            for mode,r in value.items():result[mode].append(r)
            if index%100==0:print(json.dumps(dict(stage='extract_gt' if gt else 'extract_oof',images=index)),flush=True)
    dump(path,result);return result


def summarize_hits(records,hits):
    per={};total=dict(tp=0,fp=0,fn=0)
    for r,hit in zip(records,hits,strict=True):
        c=br.counts(r['y'],hit);dest=per.setdefault(r['group'],dict(tp=0,fp=0,fn=0))
        for k in c:total[k]+=c[k];dest[k]+=c[k]
    return dict(all=br.metrics(total),groups={g:br.metrics(c) for g,c in sorted(per.items())})


def masks(records,policy=None,cap=True):
    output=[]
    for r in records:
        choice=policy[r['group']] if policy else dict(key='base',fit=None,gain=0,threshold=8,second=20)
        z=br.score(r['features'],choice['key'],choice['fit'],choice['gain'])
        output.append(br.cap(z,choice['threshold'],choice['second']) if cap else z>=8)
    return output


def diagnose(records):
    names=['border','repeat','broad_background','crowded_noise','other'];result={};private=[]
    for group in ['G04','G03']:
        exclusive=dict.fromkeys(names,0);rescued=dict.fromkeys(names[:-1],0)
        for r in records:
            if r['group']!=group:continue
            f=r['features'];z=br.score(f)
            c,s=(f['centres']['base'],f['scales']['base']) if f['n']>=6 else (ir_blob.FALLBACK_CENTRE,ir_blob.FALLBACK_SCALE)
            denom=max(s,3.)
            cf=[(f['peaks']['edge0']-c)/denom,(f['peaks']['repeat']-c)/denom,np.maximum((f['peaks']['large']-c)/denom,f['temp']),br.score(f,'trim2')]
            for i in np.flatnonzero(r['y']&(z<8)):
                values=[float(x[i]) for x in cf];qualify=[j for j,v in enumerate(values) if v>=8]
                for j in qualify:rescued[names[j]]+=1
                reason=names[max(qualify,key=lambda j:values[j]-z[i])] if qualify else 'other';exclusive[reason]+=1
                xy=np.asarray(f['peak_xy'])[i].tolist();span=np.asarray(f['warm_span'])[i].tolist()
                private.append(dict(sample_id=r['sample_id'],module=int(i),source_instance_index=int(r['instance_indices'][i]),group=group,original_z=float(z[i]),counterfactual_z=values,reason=reason,
                    peak_xy=xy,peak_in_border=bool(xy[0]<2 or xy[0]>=46 or xy[1]<2 or xy[1]>=30),warm_component_span=span,module_temperature_z=float(f['temp'][i])))
        result[group]=dict(missed=sum(exclusive.values()),exclusive=exclusive,nonexclusive_rescues=rescued)
    return result,private


def metadata(a,samples):
    manifest=a.root/'prepared/train.json';oof=a.root/'pipeline/oof-best.json'
    pixel=hashlib.sha256()
    for s in samples:
        pixel.update(bytes.fromhex(sha(s.images['image'].uri.split('rgbfile:',1)[-1])))
    dataset=hashlib.sha256((sha(manifest)+pixel.hexdigest()).encode()).hexdigest()
    split=hashlib.sha256(json.dumps(sorted((s.sample_id,s.group_id) for s in samples),separators=(',',':')).encode()).hexdigest()
    deps=[str(p.relative_to(REPO)).replace('\\','/') for p in sorted((REPO/'src/aicup_solar').glob('*.py'))]+['scripts/wp13_blob_recall.py']
    identity=dict(dataset_version='train-manifest-ir-pixels-sha256:'+dataset,split_sha256=split,
        evaluator_version='official-soft-tiou-sha256:'+sha(REPO/'src/aicup_solar/official_scoring.py')+';count-f1-v1',
        manifest_sha256=sha(manifest),ir_pixel_manifest_sha256=pixel.hexdigest(),oof_sha256=sha(oof) if oof.exists() else None,
        dependencies={p:sha(REPO/p) for p in deps},code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip())
    return identity


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pin','run']);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.out.resolve().is_relative_to(REPO) or a.out.resolve().is_relative_to((a.root.parents[1]/'data').resolve()):p.error('Outputs must be outside repository and original data')
    a.out.mkdir(parents=True,exist_ok=True)
    samples=[s for s in samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR']
    identity=metadata(a,samples);specpath=REPO/f'configs/experiments/{TASK}.json';spec=json.loads(specpath.read_text())
    if a.action=='pin':
        spec.update(git_commit=identity['code_commit'],dataset_version=identity['dataset_version']);validate_spec(spec);dump(specpath,spec)
        taskpath=REPO/f'collaboration/tasks/{TASK}.json';task=json.loads(taskpath.read_text());task['validation']={k:identity[k] for k in ['dataset_version','split_sha256','evaluator_version']};task['revision']+=1;task['updated_at']=datetime.now(timezone.utc).isoformat();dump(taskpath,task)
        identity['spec_sha256']=sha(specpath);dump(a.out/'identity.json',identity);print(json.dumps(identity));return
    validate_spec(spec);saved=json.loads((a.out/'identity.json').read_text())
    if identity|dict(spec_sha256=sha(specpath))!=saved:raise ValueError('Inputs/code/spec changed since pin; use a new run')
    start=time.perf_counter();data=extract_all(samples,True,a.out/'gt-features.json',a.workers);gray=data['gray'];groups=sorted({r['group'] for r in gray})
    diagnosis,private=diagnose(gray);dump(a.out/'miss-diagnosis.json',private)
    policy={};search={}
    for group in groups:
        policy[group],search[group]=br.select(gray,group,spec)
        print(json.dumps(dict(stage='selected',held=group,choice={k:v for k,v in policy[group].items() if k!='training'})),flush=True)
    dump(a.out/'policy.json',policy);dump(a.out/'training-search.json',search)
    results={}
    for mode,records in data.items():
        results[mode]=dict(original=summarize_hits(records,masks(records,cap=False)),cap=summarize_hits(records,masks(records)),improved=summarize_hits(records,masks(records,policy)))
    reference=results['gray']['cap'];new=results['gray']['improved'];gates=dict(all_f1=new['all']['f1']>=.777 and new['all']['f1']-reference['all']['f1']>=.02,
        g02=new['groups']['G02']['f1']>=reference['groups']['G02']['f1'],false_positives=all(c['fp']<=int(np.floor(1.2*reference['groups'][g]['fp']+1e-9)) for g,c in new['groups'].items()),
        recolour=all(new['all']['f1']-results[m]['improved']['all']['f1']<=.05 for m in ['INFERNO','MAGMA','HOT']))
    accepted=all(gates.values());dump(a.out/'gt-summary.json',dict(identity=saved,diagnosis=diagnosis,results=results,gates=gates,accepted=accepted))
    oofpath=a.root/'pipeline/oof-best.json'
    if not oofpath.exists():
        dump(a.out/'summary.json',dict(gt_complete=True,oof_available=False,gpu_not_started=True));print('OOF missing: stop; no GPU run');return
    oof=[s for s in samples_from_json(oofpath.read_text(encoding='utf-8')) if s.metadata['modality']=='IR'];truth={s.sample_id:s for s in samples}
    if {s.sample_id for s in oof}!=set(truth):raise ValueError('OOF coverage mismatch')
    for s in oof:
        t=truth[s.sample_id]
        if s.group_id!=t.group_id or s.size!=t.size or s.images!=t.images:raise ValueError('OOF image/group identity differs')
    nonempty=[s for s in oof if s.instances];features=extract_all(nonempty,False,a.out/'oof-features.json',a.workers)['gray'];oofmap={s.sample_id:s for s in oof};soft={}
    for mode in ['original','cap','improved']:
        selected=masks(features,policy if mode=='improved' else None,cap=mode!='original');pred={}
        for r,hit in zip(features,selected,strict=True):
            pred[r['sample_id']]=[Instance(i.polygon,'hotspot' if h else 'solar_panel') for i,h in zip(oofmap[r['sample_id']].instances,hit,strict=True)]
        hot_truth={k:[i for i in v.instances if i.label=='hotspot'] for k,v in truth.items()}
        hot_pred={k:[i for i in v if i.label=='hotspot'] for k,v in pred.items()}
        measured=official_evaluate(hot_truth,hot_pred)
        soft[mode]=dict(all=measured['per_class']['hotspot'],groups={})
        for group in groups:
            keys=[s.sample_id for s in samples if s.group_id==group]
            soft[mode]['groups'][group]=official_evaluate(hot_truth,hot_pred,subset=keys)['per_class']['hotspot']
    for path,digest in saved['dependencies'].items():
        if sha(REPO/path)!=digest:raise ValueError('Source dependency changed during experiment')
    result=dict(identity=saved,diagnosis=diagnosis,results=results,gates=gates,accepted=accepted,soft_iou=soft,seconds=time.perf_counter()-start,hardware=platform.platform()+' CPU-only',
                oof_images=len(oof),oof_modules=sum(len(s.instances) for s in oof),gt_images=len(samples),gt_modules=sum(len(r['y']) for r in gray),
                policy={g:{k:v for k,v in v.items() if k!='training'} for g,v in policy.items()})
    dump(a.out/'summary.json',result);print(json.dumps(dict(accepted=accepted,gates=gates,count_f1={k:v['all']['f1'] for k,v in results['gray'].items()},soft_f1={k:v['all']['f1'] for k,v in soft.items()},seconds=result['seconds'])),flush=True)


if __name__=='__main__':main()
