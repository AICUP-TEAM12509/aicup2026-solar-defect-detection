"""WP10 training-only generated-bank preparation, source validation and refit."""
import argparse,json,sys,hashlib,subprocess,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,torch
from aicup_solar import provenance,module_cls as mc,module_split as ms
from aicup_solar.schema import samples_from_json
from aicup_solar.anomaly_validation import source_splits,ordered_split,binary_metrics
from aicup_solar.generated_anomalies import fit_parameters,inject_frame,IR_TYPES,EO_TYPES
from aicup_solar.generated_dataset import GeneratedCrops
from aicup_solar.crop_bank import IndexedBank
from module_cls import fit_model,predict


def hash_indices(indices):return hashlib.sha256(np.asarray(indices,dtype=np.int64).tobytes()).hexdigest()


def gpu_available():
    value=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    free=int(value.splitlines()[0].strip())
    print(json.dumps(dict(stage='gpu_preflight',free_mib=free)),flush=True)
    if free<12000:raise RuntimeError(f'GPU occupied: only {free} MiB free; no other process was stopped')


def generated_bank(a,samples,rows,train,records,name):
    mode='only' if a.synthetic_only else 'mixed';out=a.output/'generated'/a.generation_version/f'{a.modality}-{a.validation}-{name}-{mode}'
    normal=np.array([i for i in train if rows[i,2]==0]);groups=sorted({samples[int(rows[i,0])].group_id for i in train})
    allowed_samples=set(rows[train,0].tolist())
    chosen_records=[r for r in records if r['modality']==a.modality and r['sample'] in allowed_samples]
    parameters=fit_parameters(chosen_records,groups,a.modality,a.synthetic_only)
    generator=Path(__file__).resolve().parents[1]/'src/aicup_solar/generated_anomalies.py'
    identity=dict(parameters=parameters,normal_rows_sha256=hash_indices(normal),per_group=a.per_group,seed=a.seed,
                  generator_sha256=provenance.file_sha(generator),modality=a.modality,validation=a.validation,case=name)
    info=out/'info.json'
    if info.exists():
        old=json.loads(info.read_text())
        if old['identity']!=identity:raise ValueError('Generated bank identity changed; use a new output root')
        for key in ['x','y']:
            if provenance.file_sha(out/f'{key}.npy')!=old[f'{key}_sha256']:raise ValueError('Generated bank changed')
        return out,old
    out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(a.seed);selected=[]
    for group in groups:
        pool=[i for i in normal if samples[int(rows[i,0])].group_id==group]
        if pool:selected.extend(np.sort(rng.choice(pool,a.per_group,replace=len(pool)<a.per_group)).tolist())
    if not selected:raise ValueError('No permitted normal generation sources')
    size=(192,320) if a.modality=='EO' else (96,160)
    x=np.lib.format.open_memmap(out/'x.tmp',mode='w+',dtype=np.uint8,shape=(2*len(selected),*size,3));y=np.tile([1,0],len(selected)).astype(np.uint8)
    positives=EO_TYPES[:3] if a.modality=='EO' else IR_TYPES[:-1];negatives=EO_TYPES[3:] if a.modality=='EO' else IR_TYPES[-1:]
    last=None;image=None
    for k,index in enumerate(selected):
        i,j,_=rows[index];sample=samples[int(i)]
        if last!=i:image=ms.read_rgb(sample.images['image'].uri);last=i
        quad=mc.module_quad(sample.instances[int(j)].polygon)
        for side,kinds in enumerate([positives,negatives]):
            kind=kinds[int(rng.integers(len(kinds)))];x[2*k+side],meta=inject_frame(image,quad,a.modality,rng,parameters,size,kind)
            if meta['positive']!=bool(y[2*k+side]):raise ValueError('Generated target mismatch')
        if k%100==0:print(json.dumps(dict(stage='generate',case=name,normal_modules=k,total=len(selected))),flush=True)
    x.flush();del x;(out/'x.tmp').replace(out/'x.npy');np.save(out/'y.npy',y)
    actual_groups=sorted({samples[int(rows[i,0])].group_id for i in selected})
    result=dict(identity=identity,groups=actual_groups,missing_groups=sorted(set(groups)-set(actual_groups)),modules=len(selected),
                x_sha256=provenance.file_sha(out/'x.npy'),y_sha256=provenance.file_sha(out/'y.npy'))
    info.write_text(json.dumps(result,indent=1),encoding='utf-8');return out,result


def main():
    p=argparse.ArgumentParser();p.add_argument('--modality',choices=['EO','IR'],required=True);p.add_argument('--ratio',type=float,default=0)
    p.add_argument('--synthetic-only',action='store_true');p.add_argument('--validation',choices=['source','anonymous70','final'],default='source')
    p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp10'));p.add_argument('--tag',required=True)
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--iters',type=int,default=100);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--per-group',type=int,default=64)
    p.add_argument('--generation-version',choices=['v1','v2'],default='v1')
    p.add_argument('--lr',type=float,default=5e-4);p.add_argument('--arch',default='resnet34');a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    import re,portalocker
    if not re.fullmatch('[A-Za-z0-9_-]+',a.tag):p.error('Invalid tag')
    if a.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.output.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Private outputs outside repo and original data required')
    if not 0<=a.ratio<=1:p.error('Invalid ratio')
    a.output.mkdir(parents=True,exist_ok=True);manifest=Path('D:/aicup-solar/runs/wp7/prepared/train.json');samples=samples_from_json(manifest.read_text(encoding='utf-8'))
    records=json.loads((a.output/'generation-statistics.json').read_text())
    if records['manifest_sha256']!=provenance.file_sha(manifest):raise ValueError('Calibration manifest changed')
    bank=Path('D:/aicup-solar/runs/wp9/banks')/a.modality;rows=np.load(bank/'rows.npy')
    bank_info=json.loads((bank/'info.json').read_text())
    if bank_info['manifest_sha']!=provenance.file_sha(manifest):raise ValueError('Real crop bank manifest mismatch')
    for i,j,label in rows:
        if samples[int(i)].metadata['modality']!=a.modality or int(samples[int(i)].instances[int(j)].label!='solar_panel')!=label:raise ValueError('Real crop bank labels mismatch')
    if a.validation=='source':cases=source_splits(samples,a.modality)
    elif a.validation=='anonymous70':tr,va=ordered_split(samples,a.modality,allow_anonymous_proxy=True);cases=[('anonymous70',tr,va)]
    else:cases=[('all',[i for i,s in enumerate(samples) if s.metadata['modality']==a.modality],[])]
    reports=[];models=a.output/'models';models.mkdir(exist_ok=True)
    with portalocker.Lock(str(a.output/'gpu.lock'),mode='a',timeout=1):
        for ordinal,(name,tr,va) in enumerate(cases):
            train=np.flatnonzero(np.isin(rows[:,0],tr));val=np.flatnonzero(np.isin(rows[:,0],va))
            excluded=[]
            if a.synthetic_only:
                clean={i for i in tr if all(x.label=='solar_panel' for x in samples[i].instances)}
                excluded=sorted({samples[i].group_id for i in tr}-{samples[i].group_id for i in clean})
                train=np.flatnonzero(np.isin(rows[:,0],list(clean)))
            generated=meta=None
            if a.ratio or a.synthetic_only:generated,meta=generated_bank(a,samples,rows,train,records['records'],name)
            identity=dict(tag=a.tag,modality=a.modality,case=name,validation=a.validation,ratio=a.ratio,synthetic_only=a.synthetic_only,
                          epochs=a.epochs,iters=a.iters,batch=a.batch,workers=a.workers,seed=a.seed+ordinal,lr=a.lr,arch=a.arch,
                          manifest_sha256=provenance.file_sha(manifest),train_sha256=hash_indices(train),validation_sha256=hash_indices(val),
                          generated_info_sha256=provenance.file_sha(generated/'info.json') if generated else None,
                          train_groups=sorted({samples[int(rows[i,0])].group_id for i in train}),excluded_unclean_groups=excluded)
            identity.update(bank=bank_info,classes=1,task='binary',recipe='generated')
            path=models/(f'{a.modality}-{a.tag}-final.pt' if a.validation=='final' else f'{a.modality}-{a.tag}-{a.validation}-{name}.pt')
            start=time.perf_counter();gpu_available()
            if path.exists():
                state=torch.load(path,map_location='cpu',weights_only=True)
                if state['identity']!=identity:raise ValueError('Refusing mismatched completed weights')
                model=mc.ModuleNet(pretrained=False).cuda().eval();model.load_state_dict(state['model'])
            else:
                dataset=GeneratedCrops(bank/'x.npy',train,rows[train,2],generated,a.iters*a.batch,a.seed+ordinal,a.ratio,a.synthetic_only)
                model=fit_model(IndexedBank(bank/'x.npy',train),rows[train,2],a,a.seed+ordinal,dataset=dataset)
                temporary=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),identity=identity,code_snapshot=os.environ.get('AICUP_CODE_SNAPSHOT','unfrozen')),temporary);temporary.replace(path)
            prob=predict(model,IndexedBank(bank/'x.npy',val),batch=64);np.savez(path.with_suffix('.predictions.npz'),rows=val,y=rows[val,2],p=prob)
            result=dict(case=name,validation=a.validation,modality=a.modality,tag=a.tag,metrics=binary_metrics(rows[val,2],prob),
                        ratio=a.ratio,synthetic_only=a.synthetic_only,excluded_unclean_groups=excluded,generated=meta,
                        checkpoint=str(path),sha256=provenance.file_sha(path),seconds=time.perf_counter()-start)
            reports.append(result);(a.output/f'{a.modality}-{a.tag}-{a.validation}-report.json').write_text(json.dumps(reports,indent=1),encoding='utf-8')
            print(json.dumps(result),flush=True);del model;torch.cuda.empty_cache()


if __name__=='__main__':main()
