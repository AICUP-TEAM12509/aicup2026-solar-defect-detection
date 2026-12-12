"""WP14 staged, serial GPU runner. Use -I; all private artifacts external."""
import argparse,hashlib,json,os,subprocess,sys,time
os.environ.setdefault('TORCH_HOME','D:/aicup-solar/cache/torch')
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
import cv2,numpy as np,torch,yaml
import torch.nn.functional as F
from aicup_solar import relative_ir as ri,module_cls as mc,module_split as ms
from aicup_solar.schema import samples_from_json
from aicup_solar.compute import validate_spec

SPEC=REPO/'configs/experiments/linick-wp14-stage1.json'
MODES=['gray','INFERNO','MAGMA','HOT']


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    def conv(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=1,allow_nan=False,default=conv),encoding='utf-8')


def protect_existing_inputs(out,identity):
    """Pinning must not silently bless stale banks after input/source changes."""
    previous=Path(out)/'identity.json'
    if previous.exists() and (Path(out)/'banks').exists():
        saved=json.loads(previous.read_text());saved.pop('spec_sha256',None)
        if saved!=identity:raise FileExistsError('Existing banks belong to other inputs/source; choose a new --out')


def load(a):
    truth=[s for s in samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR']
    oof=[s for s in samples_from_json((a.root/'pipeline/oof-best.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR']
    lookup={s.sample_id:s for s in truth}
    if len(lookup)!=len(truth) or len(oof)!=len(truth) or {s.sample_id for s in oof}!=set(lookup):raise ValueError('OOF coverage mismatch')
    for s in oof:
        t=lookup[s.sample_id]
        if (s.size,s.images,s.group_id)!=(t.size,t.images,t.group_id):raise ValueError('OOF source differs')
    return truth,oof


def slices(samples):
    output=[];groups=[];labels=[];offset=0
    for s in samples:
        n=len(s.instances);output.append((s.sample_id,offset,offset+n));offset+=n
        groups.extend([s.group_id]*n);labels.extend([i.label=='hotspot' for i in s.instances])
    return output,np.array(groups),np.array(labels,np.float32)


def prepare_one(args):
    sample,mode,epoch,seed=args;cv2.setNumThreads(1)
    image=ms.read_rgb(sample.images['image'].uri)
    rng=np.random.default_rng([seed,epoch+1,int(hashlib.sha256(sample.sample_id.encode()).hexdigest()[:8],16)])
    if mode=='train':
        if rng.random()<.5:image=ri.recolour(image,ri.PALETTES[int(rng.integers(5))],int(rng.integers(60,96)))
    elif mode!='gray':image=ri.recolour(image,mode,90)
    polygons=[i.polygon for i in sample.instances]
    maps,z=ri.canonical_maps(image,polygons);view=mc.classifier_view(image,'IR')
    x=np.stack([mc.warp(view,mc.module_quad(p)) for p in polygons]) if polygons else np.empty((0,96,160,3),np.uint8)
    return x,maps.astype(np.float16),z


def prepare_bank(a,samples,name,mode,epoch,pool):
    directory=a.out/'banks'/name;directory.mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256(json.dumps([(s.sample_id,s.group_id,len(s.instances)) for s in samples]).encode()).hexdigest()
    identity=dict(mode=mode,epoch=epoch,seed=42,source_signature=signature,code_sha=sha(REPO/'src/aicup_solar/relative_ir.py'))
    info=directory/'complete.json'
    if info.exists():
        saved=json.loads(info.read_text())
        if saved['identity']!=identity:raise ValueError('Bank identity changed')
        if any(sha(directory/name)!=digest for name,digest in saved['files'].items()):raise ValueError('Bank contents changed')
        return
    n=sum(len(s.instances) for s in samples)
    x=np.lib.format.open_memmap(directory/'x.npy',mode='w+',dtype=np.uint8,shape=(n,96,160,3))
    fields=np.lib.format.open_memmap(directory/'fields.npy',mode='w+',dtype=np.float16,shape=(n,32,48,2))
    z=np.lib.format.open_memmap(directory/'z.npy',mode='w+',dtype=np.float32,shape=(n,))
    offset=0;start=time.perf_counter()
    for j,(rgb,maps,score) in enumerate(pool.map(prepare_one,[(s,mode,epoch,42) for s in samples],chunksize=3)):
        stop=offset+len(rgb);x[offset:stop]=rgb;fields[offset:stop]=maps;z[offset:stop]=score;offset=stop
    x.flush();fields.flush();z.flush();del x,fields,z
    dump(info,dict(identity=identity,files={name:sha(directory/name) for name in ['x.npy','fields.npy','z.npy']}));print(json.dumps(dict(stage='bank',name=name,modules=n,seconds=time.perf_counter()-start)),flush=True)


class TrainDataset(torch.utils.data.Dataset):
    def __init__(self,out,indices,labels,variant,length,seed,epoch):
        self.out=Path(out);self.indices=indices;self.labels=labels;self.variant=variant;self.length=length;self.seed=seed;self.epoch=epoch
        self.pools=[np.flatnonzero(labels==0),np.flatnonzero(labels==1)];self.bank_epoch=None

    def __len__(self):return self.length

    def __getitem__(self,item):
        cv2.setNumThreads(1)
        epoch=self.epoch.value
        if self.bank_epoch!=epoch:
            folder=self.out/'banks'/('gt-gray' if self.variant=='baseline' else f'gt-e{epoch:02d}')
            self.x=np.load(folder/'x.npy',mmap_mode='r');self.fields=None if self.variant=='baseline' else np.load(folder/'fields.npy',mmap_mode='r');self.bank_epoch=epoch
        rng=np.random.default_rng([self.seed,epoch,item])
        pool=self.pools[int(rng.random()<.3)]
        if not len(pool):pool=self.pools[0] if len(self.pools[0]) else self.pools[1]
        local=int(pool[int(rng.integers(len(pool)))]);k=int(self.indices[local])
        value=mc.augment(self.x[k],rng,0) if self.variant=='baseline' else ri.augment_input(self.x[k],self.fields[k].astype(np.float32),rng)
        return torch.from_numpy(value),torch.tensor(float(self.labels[local]))


@torch.no_grad()
def predict(model,a,variant,groups,excluded,deadline):
    result={};which=np.flatnonzero(np.isin(groups,excluded))
    for mode in MODES:
        folder=a.out/'banks'/('oof-'+mode);x=np.load(folder/'x.npy',mmap_mode='r');fields=np.load(folder/'fields.npy',mmap_mode='r')
        out=np.full(len(groups),np.nan,np.float32)
        for start in range(0,len(which),128):
            if time.perf_counter()>=deadline:raise RuntimeError('8 GPU-hour hard limit reached during inference')
            ix=which[start:start+128]
            values=np.stack([ri.make_input(x[i],fields[i].astype(np.float32),relative=variant!='baseline') for i in ix])
            xb=torch.from_numpy(values).cuda()
            with torch.autocast('cuda'):
                logits=sum(model(v).float() for v in [xb,xb.flip(-1),xb.flip(-2),xb.flip(-1).flip(-2)])/4
            out[ix]=torch.sigmoid(logits[:,0]).cpu().numpy()
        result[mode]=out
    return result


def gpu_idle():
    from aicup_solar.gpu_guard import require_idle
    require_idle()


def train_one(a,variant,train_groups,seed,groups,labels,eval_groups,case):
    import multiprocessing as mp
    import portalocker
    spec=json.loads(SPEC.read_text());p=spec['parameters']
    folder=a.out/'models';folder.mkdir(exist_ok=True)
    name=f'wp14-{variant}-{case}-s{seed}-v1';path=folder/(name+'.pt');predpath=folder/(name+'.npz');record=folder/(name+'.json')
    identity=dict(variant=variant,train_groups=sorted(train_groups),seed=seed,spec_sha=sha(SPEC),run_identity=sha(a.out/'identity.json'))
    if record.exists():
        saved=json.loads(record.read_text())
        if saved['identity']!=identity or saved['checkpoint_sha']!=sha(path) or saved['probability_sha']!=sha(predpath):raise ValueError('Model/cache provenance mismatch')
        return {k:v for k,v in np.load(predpath).items()},saved
    if path.exists() or predpath.exists():raise FileExistsError('Incomplete existing weight/cache; refusing to overwrite: '+str(path))
    budget_path=a.out/'gpu-budget.json';budget=json.loads(budget_path.read_text()) if budget_path.exists() else dict(seconds=0,runs=[])
    if budget.get('active'):raise RuntimeError('Previous GPU job was interrupted; account its duration before resuming')
    if budget['seconds']+max([r['seconds'] for r in budget['runs']]+[600])>8*3600:raise RuntimeError('Insufficient remaining 8-hour GPU budget for next model')
    gpu_idle();indices=np.flatnonzero(np.isin(groups,train_groups));y=labels[indices]
    start=time.perf_counter();budget['active']=dict(name=name,started=datetime.now(timezone.utc).isoformat());dump(budget_path,budget)
    with portalocker.Lock(str(a.out/'gpu.lock'),mode='a',timeout=1):
        torch.set_num_threads(4);torch.manual_seed(seed);np.random.seed(seed);torch.backends.cudnn.benchmark=True
        torch.cuda.reset_peak_memory_stats()
        model=(mc.ModuleNet() if variant=='baseline' else ri.RelativeIRNet()).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=1e-2)
        schedule=torch.optim.lr_scheduler.OneCycleLR(optimizer,p['lr'],total_steps=p['epochs']*p['iters'],pct_start=.1)
        scaler=torch.amp.GradScaler();epoch_value=mp.Value('i',0)
        dataset=TrainDataset(a.out,indices,y,variant,p['iters']*p['batch'],seed,epoch_value)
        loader=torch.utils.data.DataLoader(dataset,batch_size=p['batch'],num_workers=p['workers'],persistent_workers=True,drop_last=True)
        try:
            model.train()
            for epoch in range(p['epochs']):
                epoch_value.value=epoch;total=0.
                for xb,yb in loader:
                    if budget['seconds']+time.perf_counter()-start>=8*3600:raise RuntimeError('8 GPU-hour hard limit reached')
                    xb=xb.cuda(non_blocking=True);yb=yb.cuda(non_blocking=True)
                    with torch.autocast('cuda'):logits=model(xb)
                    loss=F.binary_cross_entropy_with_logits(logits[:,0].float(),yb)
                    optimizer.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();schedule.step();total+=float(loss.detach())
                print(json.dumps(dict(stage='epoch',model=name,epoch=epoch,loss=total/p['iters'],elapsed=time.perf_counter()-start)),flush=True)
            model.eval();temporary=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),identity=identity),temporary);temporary.replace(path)
            del loader,dataset
            values=predict(model,a,variant,eval_groups,sorted(set(eval_groups)-set(train_groups)),start+8*3600-budget['seconds'])
            np.savez(predpath,**values)
            row=dict(identity=identity,seconds=time.perf_counter()-start,peak_vram_bytes=torch.cuda.max_memory_allocated(),checkpoint_sha=sha(path),probability_sha=sha(predpath))
            dump(record,row)
        finally:
            budget['seconds']+=time.perf_counter()-start;budget['runs'].append(dict(name=name,seconds=time.perf_counter()-start));budget.pop('active',None);dump(budget_path,budget)
            del model;torch.cuda.empty_cache()
    print(json.dumps(dict(stage='model_complete',name=name,seconds=row['seconds'],gpu_seconds=budget['seconds'])),flush=True)
    return values,row


def calibration_ids(truth,groups):return {s.sample_id for s in truth if s.group_id in groups}


def evaluate_stage(a,truth,oof,folds):
    _,train_groups,labels=slices(truth);oof_slices,eval_groups,_=slices(oof)
    scorer=ri.SoftHotspot({s.sample_id:s for s in truth},{s.sample_id:[i.polygon for i in s.instances] for s in oof},oof_slices)
    z={m:np.load(a.out/'banks'/('oof-'+m)/'z.npy') for m in MODES}
    thresholds=json.loads(SPEC.read_text())['parameters']['thresholds'];inner={};records=[]
    # Three singleton-fold classifiers supply both inner directions for all outers.
    for variant in ['baseline','relative_palette']:
        inner[variant]={}
        for k,g in enumerate(folds):
            inner[variant][k],row=train_one(a,variant,g,42,train_groups,labels,eval_groups,f'inner{k}');records.append(row)
    combined={name:{mode:np.zeros(len(eval_groups),bool) for mode in MODES} for name in ['blob8','baseline','baseline_blob8','relative_palette','relative_palette_blob8']}
    for m in MODES:combined['blob8'][m]=z[m]>=8
    fold_rows=[]
    for k,held in enumerate(folds):
        allowed=sorted(set(train_groups)-set(held));ids=calibration_ids(truth,allowed);outer_ids=calibration_ids(truth,held);mask=np.isin(eval_groups,held)
        row=dict(fold=k,thresholds={},metrics={})
        for variant in ['baseline','relative_palette']:
            probabilities={m:np.zeros(len(eval_groups),np.float32) for m in MODES}
            for j in range(3):
                if j==k:continue
                val=next(h for h in range(3) if h not in [j,k]);va=np.isin(eval_groups,folds[val])
                for m in MODES:
                    values=inner[variant][j][m][va]
                    if not np.isfinite(values).all():raise ValueError('Missing inner predictions')
                    probabilities[m][va]=values
            chosen={}
            for merge in [False,True]:
                name=variant+('_blob8' if merge else '')
                threshold,table=ri.select_threshold(scorer,probabilities,z,ids,thresholds,merge)
                chosen[name]=threshold;row['thresholds'][name]=dict(value=threshold,inner_search=table)
            pred,record=train_one(a,variant,allowed,42+k,train_groups,labels,eval_groups,f'outer{k}');records.append(record)
            for name,t in chosen.items():
                row['metrics'][name]={}
                for m in MODES:
                    if not np.isfinite(pred[m][mask]).all():raise ValueError('Missing outer probability')
                    hit=(pred[m]>=t)|((z[m]>=8) if name.endswith('_blob8') else False)
                    combined[name][m][mask]=hit[mask];row['metrics'][name][m]=scorer.score(hit,outer_ids)
        row['metrics']['blob8']={m:scorer.score(z[m]>=8,outer_ids) for m in MODES}
        fold_rows.append(row);dump(a.out/'stage1-progress.json',fold_rows)
    results={name:{m:scorer.score(hit) for m,hit in modes.items()} for name,modes in combined.items()}
    mean={name:float(np.mean([v[m]['f1'] for m in MODES[1:]])) for name,v in results.items()}
    control=max(['blob8','baseline','baseline_blob8'],key=lambda name:mean[name]);candidate=max(['relative_palette','relative_palette_blob8'],key=lambda name:mean[name])
    result=dict(results=results,recolour_mean=mean,strongest_control=control,best_main=candidate,stage1_pass=mean[candidate]>mean[control],folds=fold_rows,gpu_budget=json.loads((a.out/'gpu-budget.json').read_text()),models=records,seed=42,uncertainty='one seed only; stage2 required before acceptance')
    dump(a.out/'stage1-summary.json',result);print(json.dumps(dict(stage='stage1_complete',means=mean,stage1_pass=result['stage1_pass'],gpu_seconds=result['gpu_budget']['seconds'])),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pin','prepare','stage1']);p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'));p.add_argument('--out',type=Path,default=Path('D:/aicup-solar/runs/wp14'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.out.resolve().is_relative_to(REPO) or a.out.resolve().is_relative_to(Path('D:/aicup-solar/data')):p.error('Private output outside repo and original data required')
    a.out.mkdir(parents=True,exist_ok=True);truth,oof=load(a);spec=json.loads(SPEC.read_text());folds=yaml.safe_load((REPO/'configs/official_split.yaml').read_text())['folds']
    split=hashlib.sha256(json.dumps(dict(folds=folds,inner='two remaining fixed folds',assignment=sorted((s.sample_id,s.group_id) for s in truth)),sort_keys=True).encode()).hexdigest()
    dependencies={str(f.relative_to(REPO)).replace('\\','/'):sha(f) for f in (list((REPO/'src/aicup_solar').glob('*.py'))+[Path(__file__)])}
    pixels=hashlib.sha256()
    for sample in truth:pixels.update(bytes.fromhex(sha(sample.images['image'].uri.split('rgbfile:',1)[-1])))
    identity=dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),manifest_sha=sha(a.root/'prepared/train.json'),ir_pixel_manifest_sha256=pixels.hexdigest(),geometry_sha=sha(a.root/'pipeline/oof-best.json'),split_sha256=split,dependencies=dependencies)
    if a.action=='pin':
        protect_existing_inputs(a.out,identity)
        spec['git_commit']=identity['code_commit'];validate_spec(spec);dump(SPEC,spec);identity['spec_sha256']=sha(SPEC);dump(a.out/'identity.json',identity)
        print(json.dumps(dict(pinned=identity['code_commit'],split=split)));return
    validate_spec(spec);saved=json.loads((a.out/'identity.json').read_text())
    if identity|dict(spec_sha256=sha(SPEC))!=saved:raise ValueError('Code/data/spec changed since pin; use new run')
    if a.action=='prepare':
        start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=4) as pool:
            prepare_bank(a,truth,'gt-gray','gray',-1,pool)
            for epoch in range(12):prepare_bank(a,truth,f'gt-e{epoch:02d}','train',epoch,pool)
            for mode in MODES:prepare_bank(a,oof,'oof-'+mode,mode,-1,pool)
        dump(a.out/'prepare-summary.json',dict(seconds=time.perf_counter()-start,bytes=sum(p.stat().st_size for p in (a.out/'banks').rglob('*') if p.is_file())));return
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    for folder in (a.out/'banks').iterdir():
        saved_bank=json.loads((folder/'complete.json').read_text())
        if any(sha(folder/name)!=digest for name,digest in saved_bank['files'].items()):raise ValueError('Bank contents changed')
    evaluate_stage(a,truth,oof,folds)


if __name__=='__main__':main()
