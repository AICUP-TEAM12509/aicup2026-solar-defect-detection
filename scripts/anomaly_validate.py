"""WP9 training-only source generalisation baselines; run with python -I."""
import argparse,csv,json,shutil,sys,time,zipfile,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from aicup_solar import provenance
from aicup_solar.schema import samples_from_json
from aicup_solar.crop_bank import IndexedBank,RelativeBank
from aicup_solar.anomaly_dataset import AnomalyCrops
from aicup_solar.anomaly_augment import peer_medians
from aicup_solar.anomaly_validation import source_splits,ordered_split,binary_metrics
from aicup_solar.module_cls import ModuleNet
from aicup_solar.causes import cause,CAUSES
from aicup_solar import module_cls as mc,module_split as ms
from module_cls import fit_model,predict


def bank_path(a):
    suffix='-'+a.recipe if a.recipe in ['margin005','margin0'] else ''
    return a.output/'banks'/(a.modality+suffix)


def prepare(a):
    suffix='-hr' if a.modality=='EO' else ''
    source=a.root/'cls'/f'{a.modality}{suffix}-gt-crops.npz'
    folder=bank_path(a);folder.mkdir(parents=True,exist_ok=True)
    identity=dict(source_sha=provenance.file_sha(source),manifest_sha=provenance.file_sha(a.root/'prepared/train.json'),
                  size=[192,320] if a.modality=='EO' else [96,160],margin=.05 if a.recipe=='margin005' else 0. if a.recipe=='margin0' else .25)
    info=folder/'info.json'
    if info.exists():
        if json.loads(info.read_text())!=identity:raise ValueError('Bank source changed; choose new output root')
    else:
        with zipfile.ZipFile(source) as archive:
            for name in ['x.npy','rows.npy','groups.npy','texts.npy']:
                if name=='x.npy' and a.recipe in ['margin005','margin0']:continue
                target=folder/name;temporary=target.with_suffix('.tmp')
                with archive.open(name) as src,temporary.open('wb') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
                temporary.replace(target)
        if a.recipe in ['margin005','margin0']:
            samples=samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8'));rows=np.load(folder/'rows.npy')
            target=folder/'x.npy';temporary=folder/'x.tmp'
            x=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.uint8,shape=(len(rows),*identity['size'],3))
            for i in np.unique(rows[:,0]):
                s=samples[int(i)];view=mc.classifier_view(ms.read_rgb(s.images['image'].uri),a.modality)
                for k in np.flatnonzero(rows[:,0]==i):
                    x[k]=mc.warp(view,mc.module_quad(s.instances[int(rows[k,1])].polygon),size=tuple(identity['size']),margin=identity['margin'])
            x.flush();del x;temporary.replace(target)
        info.write_text(json.dumps(identity,indent=1),encoding='utf-8')
    if a.recipe=='relative' and not (folder/'peers.npy').exists():
        x=np.load(folder/'x.npy',mmap_mode='r');rows=np.load(folder/'rows.npy');temporary=folder/'peers.tmp'
        peers=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.uint8,shape=x.shape)
        for i in np.unique(rows[:,0]):
            indices=np.flatnonzero(rows[:,0]==i);peers[indices]=peer_medians(x[indices])
        peers.flush();del peers,x;temporary.replace(folder/'peers.npy')
    print(json.dumps(dict(stage='prepared',modality=a.modality,shape=list(np.load(folder/'x.npy',mmap_mode='r').shape))),flush=True)


def run(a):
    folder=bank_path(a)
    info=json.loads((folder/'info.json').read_text())
    samples=samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8'))
    if provenance.file_sha(a.root/'prepared/train.json')!=info['manifest_sha']:raise ValueError('Manifest changed')
    rows=np.load(folder/'rows.npy');labels=rows[:,2].astype(int)
    for row in rows:
        s=samples[int(row[0])]
        if s.metadata['modality']!=a.modality or int(s.instances[int(row[1])].label!='solar_panel')!=int(row[2]):
            raise ValueError('Crop labels/sample indices do not match manifest')
    bank=np.load(folder/'x.npy',mmap_mode='r')
    for k in np.linspace(0,len(rows)-1,20,dtype=int):
        i,j,_=rows[k];s=samples[int(i)]
        view=mc.classifier_view(ms.read_rgb(s.images['image'].uri),a.modality)
        expected=mc.warp(view,mc.module_quad(s.instances[int(j)].polygon),size=tuple(info['size']),margin=info['margin'])
        if not np.array_equal(bank[k],expected):raise ValueError('Cached crop differs from current baseline preprocessing')
    del bank
    print(json.dumps(dict(stage='crop_identity_verified',modality=a.modality,crops=20)),flush=True)
    classes=len(CAUSES['crack' if a.modality=='EO' else 'hotspot']) if a.task=='cause' else 1
    names=CAUSES['crack' if a.modality=='EO' else 'hotspot'] if a.task=='cause' else []
    if a.task=='cause':
        texts=np.load(folder/'texts.npy')
        labels=np.array([names.index(cause('crack' if a.modality=='EO' else 'hotspot',str(t).strip())) if row[2] else -1 for row,t in zip(rows,texts)])
    if a.validation=='final':
        cases=[('all',[i for i,s in enumerate(samples) if s.metadata['modality']==a.modality],[])]
    elif a.validation=='source':cases=source_splits(samples,a.modality,a.source_groups)
    else:
        order=None
        if a.order_csv:
            order={r['frame_id']:int(r['ordinal']) for r in csv.DictReader(a.order_csv.open(encoding='utf-8-sig'))}
        tr,va=ordered_split(samples,a.modality,order,allow_anonymous_proxy=a.validation=='anonymous70')
        cases=[(a.validation,tr,va)]
    report=[];models=a.output/'models';models.mkdir(exist_ok=True)
    report_path=a.output/f'{a.modality}-{a.tag}-{a.validation}-report.json'
    try:previous={r['case']:r for r in json.loads(report_path.read_text())}
    except (FileNotFoundError,ValueError,KeyError):previous={}
    for ordinal,(name,train,val) in enumerate(cases):
        if a.groups and name not in a.groups:continue
        context_indices=np.flatnonzero(np.isin(rows[:,0],train))
        tr=context_indices;va=np.flatnonzero(np.isin(rows[:,0],val))
        if a.task=='cause':tr=tr[labels[tr]>=0];va=va[labels[va]>=0]
        identity=dict(bank=info,tag=a.tag,validation=a.validation,case=name,epochs=a.epochs,iters=a.iters,batch=a.batch,
                      arch=a.arch,task=a.task,classes=classes,recipe=a.recipe,paired_sampler=a.paired_sampler,lr=a.lr,workers=a.workers,seed=a.seed+ordinal,train_groups=sorted({samples[i].group_id for i in train}))
        if a.recipe=='relative':identity['peer_sha']=provenance.file_sha(folder/'peers.npy')
        if a.source_groups:identity['explicit_source_groups']=sorted(set(a.source_groups))
        if a.task=='cause':
            import hashlib
            identity['target_labels_sha256']=hashlib.sha256(labels[tr].tobytes()+labels[va].tobytes()).hexdigest()
            identity['cause_names']=names
            identity['cause_rules_sha256']=provenance.file_sha(Path(__file__).resolve().parents[1]/'src/aicup_solar/causes.py')
        path=models/(f'{a.modality}-{a.tag}-final.pt' if a.validation=='final' else f'{a.modality}-{a.tag}-{a.validation}-{name}.pt')
        start=time.perf_counter()
        if path.exists():
            state=torch.load(path,map_location='cpu',weights_only=True)
            # Early A baseline checkpoints predate explicit default recipe fields.
            old=state['identity']|dict(recipe=state['identity'].get('recipe','baseline'),paired_sampler=state['identity'].get('paired_sampler',False),task=state['identity'].get('task','binary'),classes=state['identity'].get('classes',1))
            if old!=identity:raise FileExistsError(f'Refusing mismatched checkpoint: {path}')
            existing=previous.get(name)
            if a.task=='binary' and existing and existing['sha256']==provenance.file_sha(path):
                try:
                    with np.load(path.with_suffix('.predictions.npz')) as saved:
                        valid=np.array_equal(saved['rows'],va) and np.array_equal(saved['y'],labels[va]) and binary_metrics(saved['y'],saved['p'])==existing['metrics']
                    if valid:
                        report.append(existing);print(json.dumps(dict(case=name,status='reused_complete',checkpoint=str(path))),flush=True);continue
                except (OSError,ValueError,KeyError,zipfile.BadZipFile):pass
            model=ModuleNet(pretrained=False,arch=a.arch,classes=classes).cuda().eval();model.load_state_dict(state['model'])
        else:
            dataset=AnomalyCrops(folder,tr,labels[tr],a.iters*a.batch,a.seed+ordinal,a.modality,a.recipe,classes=classes,context_indices=context_indices,legacy_rng=not a.paired_sampler) if a.recipe!='baseline' or a.paired_sampler else None
            model=fit_model(IndexedBank(folder/'x.npy',tr),labels[tr],a,a.seed+ordinal,classes=classes,dataset=dataset)
            temporary=path.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),identity=identity,code_snapshot=os.environ.get('AICUP_CODE_SNAPSHOT','unfrozen')),temporary);temporary.replace(path)
        values=predict(model,(RelativeBank if a.recipe=='relative' else IndexedBank)(folder/'x.npy',va),batch=64)
        np.savez(path.with_suffix('.predictions.npz'),rows=va,y=labels[va],p=values)
        if a.task=='cause':
            guesses=values.argmax(1) if len(va) else np.zeros(0,int)
            metrics=dict(names=names,accuracy=float(np.mean(guesses==labels[va])) if len(va) else None,
                         train_counts=np.bincount(labels[tr],minlength=classes).tolist(),validation_counts=np.bincount(labels[va],minlength=classes).tolist(),
                         confusion=[[int(((labels[va]==i)&(guesses==j)).sum()) for j in range(classes)] for i in range(classes)])
        else:metrics=binary_metrics(labels[va],values)
        result=dict(case=name,modality=a.modality,validation=a.validation,recipe=a.recipe,task=a.task,metrics=metrics,
                    train_modules=len(tr),validation_modules=len(va),training_positives=int((rows[tr,2]==1).sum()),
                    checkpoint=str(path),sha256=provenance.file_sha(path),seconds=time.perf_counter()-start)
        report.append(result);print(json.dumps(result),flush=True)
        del model;torch.cuda.empty_cache()
        report_path.write_text(json.dumps(report,indent=1),encoding='utf-8')


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--modality',choices=['EO','IR'],required=True)
    p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'));p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp9'))
    p.add_argument('--tag',default='wp9-base-v1');p.add_argument('--validation',choices=['source','ordered','anonymous70','final'],default='source');p.add_argument('--order-csv',type=Path);p.add_argument('--groups',nargs='+')
    p.add_argument('--task',choices=['binary','cause'],default='binary')
    p.add_argument('--source-groups',nargs='+',help='Explicit held-out groups, including normal-only groups needed for leakage-free cross-modal validation')
    p.add_argument('--recipe',choices=['baseline','swap','margin005','margin0','relative','strong','efficientnet'],default='baseline');p.add_argument('--paired-sampler',action='store_true')
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--iters',type=int,default=300);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--lr',type=float,default=5e-4);p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--arch',default='resnet34')
    a=p.parse_args()
    if a.recipe=='efficientnet':a.arch='efficientnet_b0'
    if not sys.flags.isolated:p.error('Use python -I')
    import re
    if not re.fullmatch('[A-Za-z0-9_-]+',a.tag):p.error('Invalid tag')
    if a.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.output.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):
        p.error('Private outputs must stay outside repo and original data directory')
    a.output.mkdir(parents=True,exist_ok=True)
    if a.command=='run':
        import portalocker
        with portalocker.Lock(str(a.output/'gpu.lock'),mode='a',timeout=1):run(a)
    else:prepare(a)


if __name__=='__main__':main()
