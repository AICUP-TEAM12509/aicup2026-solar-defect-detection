"""WP21 local zero-shot module scoring. Private inputs/outputs never enter Git."""
import argparse,gc,hashlib,json,os,subprocess,sys,time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
import cv2,numpy as np,torch
from PIL import Image
from scipy.special import expit
from aicup_solar import module_cls as mc,module_split as ms,zero_shot_vlm as zs,provenance,module_cache
from aicup_solar.relative_ir import recolour,SoftHotspot
from aicup_solar.schema import samples_from_json,Instance
from aicup_solar.vlm import load_official
from aicup_solar.gpu_guard import require_idle
from aicup_solar.compute import validate_spec
TASK=REPO/'collaboration/tasks/linick-wp21-vlm-zero-shot.json';SPEC=REPO/'configs/experiments/linick-wp21-vlm-zero-shot.json'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    def conv(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=1,allow_nan=False,default=conv),encoding='utf-8')


def load_rows(a):
    samples=samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8'));result={}
    for modality in ['IR','EO']:
        folder=a.root.parent/'wp9/banks'/modality;rows=np.load(folder/'rows.npy');groups=np.load(folder/'groups.npy');label=rows[:,2].astype(bool)
        name='EO-hr-oof.npy' if modality=='EO' else 'IR-oof.npy';p=np.load(a.root/'cls'/name)
        if len(p)!=len(rows) or len(groups)!=len(rows) or not np.isfinite(p).all():raise ValueError('CNN bank rows do not align or scores incomplete')
        if not np.array_equal(rows[:,0],np.sort(rows[:,0])):raise ValueError('CNN bank must be grouped by sample')
        for (sample,index,y),group in zip(rows,groups,strict=True):
            s=samples[int(sample)]
            if s.metadata['modality']!=modality or s.group_id!=group or (s.instances[int(index)].label!='solar_panel')!=bool(y):raise ValueError('GT/CNN module identity mismatch')
        result[modality]=dict(rows=rows,groups=groups,labels=label,cnn=p)
    return samples,result


def palette_for(sample):return ['INFERNO','MAGMA','HOT'][int(hashlib.sha256(sample.sample_id.encode()).hexdigest()[:8],16)%3]


def prepare(a,samples,data):
    from aicup_solar import ir_blob
    if (a.out/'prepared.json').exists():raise FileExistsError('Prepared banks already exist; do not overwrite')
    began=time.perf_counter();summary={}
    for m,d in data.items():
        size=(192,320) if m=='IR' else (384,640);folder=a.out/'banks'/m;folder.mkdir(parents=True,exist_ok=True);rows=d['rows'];n=len(rows)
        original=np.lib.format.open_memmap(folder/'original.npy',mode='w+',dtype=np.uint8,shape=(n,*size,3))
        if m=='IR':
            coloured=np.lib.format.open_memmap(folder/'palette.npy',mode='w+',dtype=np.uint8,shape=(n,*size,3));cnn_color=np.lib.format.open_memmap(folder/'palette-cnn.npy',mode='w+',dtype=np.uint8,shape=(n,96,160,3));z=np.zeros(n,np.float32);zc=np.zeros(n,np.float32)
        for count,i in enumerate(np.unique(rows[:,0])):
            sample=samples[int(i)];rgb=ms.read_rgb(sample.images['image'].uri);indices=np.flatnonzero(rows[:,0]==i)
            polygons=[sample.instances[int(rows[j,1])].polygon for j in indices]
            for j,poly in zip(indices,polygons):original[j]=mc.warp(rgb,mc.module_quad(poly),size=size)
            if m=='IR':
                image=recolour(rgb,palette_for(sample),90);view=mc.classifier_view(image,'IR')
                z[indices]=ir_blob.module_scores(rgb,polygons)['z'];zc[indices]=ir_blob.module_scores(image,polygons)['z']
                for j,poly in zip(indices,polygons):
                    quad=mc.module_quad(poly);coloured[j]=mc.warp(image,quad,size=size);cnn_color[j]=mc.warp(view,quad)
            if count%100==0:print(json.dumps(dict(stage='prepare',modality=m,images=count)),flush=True)
        original.flush();del original
        if m=='IR':
            coloured.flush();cnn_color.flush();del coloured,cnn_color;np.save(folder/'z-original.npy',z);np.save(folder/'z-palette.npy',zc)
        summary[m]=dict(modules=n,positives=int(d['labels'].sum()),size=size)
    dump(a.out/'prepared.json',dict(seconds=time.perf_counter()-began,counts=summary,bytes=sum(p.stat().st_size for p in (a.out/'banks').rglob('*.npy'))))


def wait_idle():
    while True:
        try:return require_idle()
        except RuntimeError as e:print(json.dumps(dict(stage='wait_gpu',reason=str(e),no_process_killed=True)),flush=True);time.sleep(30)


def banks(a):
    return {(m,mode):np.load(a.out/'banks'/m/(mode+'.npy'),mmap_mode='r') for m in ['IR','EO'] for mode in (['original','palette'] if m=='IR' else ['original'])}


def pilot_indices(data):
    rng=np.random.default_rng(42);result={}
    for m,d in data.items():
        result[m]=np.sort(np.concatenate([rng.choice(np.flatnonzero(d['groups']==g),min(50,int((d['groups']==g).sum())),replace=False) for g in sorted(set(d['groups']))]))
    return result


def score_indices(a,model,processor,bank,indices,prompt,path,start,batch_size,verify=False):
    if path.exists():
        values=np.load(path,mmap_mode='r+')
        if len(values)!=len(bank):raise ValueError('Existing score shape mismatch')
    else:
        values=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(bank),));values[:]=np.nan;values.flush()
    missing=indices[~np.isfinite(values[indices])];elapsed=0.;calls=0;metadata=None;verification=None
    for j in range(0,len(missing),batch_size):
        if time.perf_counter()-start>=6*3600-10:values.flush();raise RuntimeError('Six-GPU-hour budget reached; scores checkpointed, no partial-data candidate')
        chosen=missing[j:j+batch_size];began=time.perf_counter();images=[Image.fromarray(np.asarray(bank[int(i)])) for i in chosen]
        scores,metadata=zs.score_batch(model,processor,images,[prompt]*len(images),verify_dense=verify and calls==0)
        if metadata['verification'] is not None:verification=metadata['verification']
        torch.cuda.synchronize();seconds=time.perf_counter()-began;elapsed+=seconds;calls+=1
        if not np.isfinite(scores).all():raise ValueError('Nonfinite yes/no margin')
        values[chosen]=scores
        if calls%100==0:
            values.flush();print(json.dumps(dict(stage='scoring',file=path.name,completed=j+len(chosen),requested=len(missing),seconds=elapsed)),flush=True)
    values.flush()
    return dict(new_modules=len(missing),seconds=elapsed,seconds_per_module=elapsed/len(missing) if len(missing) else None,calls=calls,last_batch=metadata,dense_verification=verification,peak_vram_mib=torch.cuda.max_memory_allocated()/2**20)


def run_pilot(a,data):
    wait_idle();torch.set_num_threads(4);torch.manual_seed(42);start=time.perf_counter();model,processor,info=load_official(dict(size=a.size,weights_root=str(a.weights),side=a.side));model.eval();torch.cuda.reset_peak_memory_stats()
    b=banks(a);indices=pilot_indices(data);prompts={r['modality']:r['text'] for r in json.loads(TASK.read_text())['prompts']};rows=[]
    folder=a.out/'scores';folder.mkdir(exist_ok=True)
    for (m,mode),bank in b.items():
        record=score_indices(a,model,processor,bank,indices[m],prompts[m],folder/f'{m}-{mode}.npy',start,a.batch,verify=not rows)
        rows.append(dict(modality=m,mode=mode,**record))
    elapsed=time.perf_counter()-start;mean=sum(r['seconds'] for r in rows)/sum(r['new_modules'] for r in rows)
    _,raw,_,_=module_cache.loads((a.root.parent/'wp12/cache-blob6.json').read_text(encoding='utf-8'))
    test_modules=sum(len(v['anomaly']) for v in raw.values());train_modules=sum(len(v) for v in b.values());projection=1.25*mean*(train_modules+test_modules)+2*info['load_seconds']+180+a.prior_gpu_seconds
    summary=dict(size=a.size,side=a.side,batch=a.batch,rows=rows,load=info,seconds=elapsed+a.prior_gpu_seconds,own_seconds=elapsed,prior_gpu_seconds=a.prior_gpu_seconds,seconds_per_module=mean,full_training_modules=train_modules,potential_test_modules=test_modules,projected_total_seconds=projection,fits_budget=projection<6*3600,head_method='two unquantized LM-head rows; no sequence-vocabulary logits')
    dump(a.out/'pilot.json',summary);print(json.dumps(dict(stage='pilot_complete',**{k:v for k,v in summary.items() if k not in ['rows','load']})),flush=True)
    del model,processor;gc.collect();torch.cuda.empty_cache()


def cnn_palette(a,samples,data):
    from module_cls import predict
    out=a.out/'banks/IR/palette-cnn-prob.npy'
    if out.exists():return
    wait_idle();torch.set_num_threads(4);rows=data['IR']['rows'];groups=data['IR']['groups'];x=np.load(a.out/'banks/IR/palette-cnn.npy',mmap_mode='r');pred=np.full(len(x),np.nan,np.float32)
    import yaml
    folds=yaml.safe_load((REPO/'configs/official_split.yaml').read_text())['folds']
    for k,held in enumerate(folds):
        ix=np.flatnonzero(np.isin(groups,held));model=mc.ModuleNet(pretrained=False).cuda().eval();state=torch.load(a.root/'cls'/f'IR-fold{k}.pt',map_location='cpu',weights_only=True);model.load_state_dict(state['model'] if 'model' in state else state)
        pred[ix]=predict(model,x[ix],batch=128);del model,state;gc.collect();torch.cuda.empty_cache()
    if not np.isfinite(pred).all():raise ValueError('Incomplete palette CNN baseline')
    np.save(out,pred)


def soft_scorer(samples,rows,modality):
    # The reusable sufficient-statistics class names its target hotspot; this
    # renaming is internal math only, never changes real EO labels or exports.
    truth={};polygons={};slices=[];offset=0
    for i in np.unique(rows[:,0]):
        s=samples[int(i)];ix=np.flatnonzero(rows[:,0]==i);instances=[s.instances[int(rows[j,1])] for j in ix]
        target='hotspot' if modality=='IR' else 'crack'
        truth[s.sample_id]=SimpleNamespace(instances=[replace(obj,label='hotspot' if obj.label==target else 'solar_panel') for obj in s.instances])
        polygons[s.sample_id]=[obj.polygon for obj in instances];slices.append((s.sample_id,offset,offset+len(ix)));offset+=len(ix)
    if not np.array_equal(rows[:,0],np.sort(rows[:,0])):raise ValueError('CNN bank row order is not grouped by sample')
    return SoftHotspot(truth,polygons,slices)


def analyze(a,samples,data):
    result={};parameters={};folder=a.out/'scores'
    for m,d in data.items():
        result[m]={};scorer=soft_scorer(samples,d['rows'],m);base0=np.load(a.out/'banks/IR/z-original.npy') if m=='IR' else d['cnn'];v0=np.load(folder/f'{m}-original.npy')
        group_ids={str(g):{samples[int(i)].sample_id for i in d['rows'][d['groups']==g,0]} for g in sorted(set(d['groups']))}
        def details(measured,values,threshold):
            for group,ids in group_ids.items():measured['groups'][group]['soft_f1']=scorer.score(np.asarray(values)>=threshold,ids)
        if not np.isfinite(v0).all():raise ValueError('Full training module scores required')
        modes=['original','palette'] if m=='IR' else ['original']
        for mode in modes:
            v=np.load(folder/f'{m}-{mode}.npy');base=np.load(a.out/'banks/IR'/f'z-{mode}.npy') if m=='IR' else d['cnn']
            if not np.isfinite(v).all():raise ValueError('Incomplete mode scores')
            scores=zs.fusion_scores(v,base,vlm_reference=v0,base_reference=base0,gate=m=='IR');results={}
            baseline=zs.group_ap(d['labels'],base,d['groups']);baseline['soft_f1']=scorer.score(base>=(8 if m=='IR' else .1))
            details(baseline,base,8 if m=='IR' else .1)
            cnn=d['cnn'] if mode=='original' else np.load(a.out/'banks/IR/palette-cnn-prob.npy')
            cnn_result=zs.group_ap(d['labels'],cnn,d['groups']);cnn_result['soft_f1']=scorer.score(cnn>=.1)
            details(cnn_result,cnn,.1)
            for name,values in scores.items():
                measured=zs.group_ap(d['labels'],values,d['groups']);best,table=zs.choose_threshold(scorer,values,name)
                measured.update(soft_f1=best,threshold_search=table,yes_fraction=float((v>0).mean()))
                details(measured,values,best['threshold'])
                results[name]=measured
            result[m][mode]=dict(baseline=baseline,cnn=cnn_result,methods=results)
        primary=result[m]['original'];best=max(primary['methods'],key=lambda name:primary['methods'][name]['macro_ap']);win=primary['methods'][best]['macro_ap']>primary['baseline']['macro_ap']
        parameters[m]=dict(method=best,threshold=primary['methods'][best]['soft_f1']['threshold'],eligible=win,macro_ap=primary['methods'][best]['macro_ap'],baseline_macro_ap=primary['baseline']['macro_ap'])
        np.savez(a.out/f'{m}-calibration-cdf.npz',vlm=np.sort(v0),baseline=np.sort(base0))
    dump(a.out/'training-summary.json',dict(results=result,selected=parameters,geometry='GT modules, exactly aligned CNN bank rows; not predicted module localization',calibration_note='Prompts fixed and model never trained; fusion/threshold selection on training labels is exploratory, not independent validation'))
    return parameters


def full(a,samples,data):
    pilot=json.loads((a.out/'pilot.json').read_text())
    if not pilot['fits_budget']:raise RuntimeError('Pilot projects beyond6h; need throughput adjustment before full run')
    started=time.perf_counter()-pilot['seconds'];cnn_palette(a,samples,data);wait_idle();torch.set_num_threads(4);torch.manual_seed(42)
    model,processor,info=load_official(dict(size=a.size,weights_root=str(a.weights),side=a.side));model.eval();b=banks(a);prompts={r['modality']:r['text'] for r in json.loads(TASK.read_text())['prompts']}
    # Pilot uses same config and leaves its completed rows in the score arrays.
    for (m,mode),bank in b.items():
        score_indices(a,model,processor,bank,np.arange(len(bank)),prompts[m],a.out/'scores'/f'{m}-{mode}.npy',started,a.batch)
    parameters=analyze(a,samples,data)
    # Candidate generation is conditional and reuses the still-loaded VLM.
    candidates(a,model,processor,prompts,parameters,started)
    dump(a.out/'complete.json',dict(seconds=time.perf_counter()-started,load=info,selected=parameters))
    del model,processor;gc.collect();torch.cuda.empty_cache()


def candidates(a,model,processor,prompts,parameters,started):
    source=a.root.parent/'wp12/cache-blob6.json';samples,raw,sentences,config=module_cache.loads(source.read_text(encoding='utf-8'));zscores=json.loads((a.root.parent/'wp12/test-blob-scores.json').read_text());summary={}
    for m,selection in parameters.items():
        if not selection['eligible']:continue
        own=[s for s in samples if s.metadata['modality']==m];rows=[];offset=0
        total=sum(len(s.instances) for s in own);scores=np.full(total,np.nan,np.float32);pending=[];pending_indices=[]
        def flush():
            if not pending:return
            if time.perf_counter()-started>=6*3600-10:raise RuntimeError('6h budget reached before candidate; no partial export')
            value,_=zs.score_batch(model,processor,pending,[prompts[m]]*len(pending));scores[np.array(pending_indices)]=value
            pending.clear();pending_indices.clear()
        for s in own:
            rgb=ms.read_rgb(s.images['image'].uri);z=np.asarray(zscores[s.sample_id]['z']) if m=='IR' else np.asarray(raw[s.sample_id]['anomaly']);start=offset
            if len(z)!=len(s.instances):raise ValueError('Test score/geometry count mismatch')
            for j,obj in enumerate(s.instances):
                required=selection['method']!='band_gate' or 4<=z[j]<8
                if required:
                    pending.append(Image.fromarray(mc.warp(rgb,mc.module_quad(obj.polygon),size=(192,320) if m=='IR' else (384,640))));pending_indices.append(offset)
                    if len(pending)==a.batch:flush()
                offset+=1
            rows.append((s.sample_id,start,offset,z))
        # At most one inference batch of test crops is resident, never all65k.
        flush()
        base=np.concatenate([r[3] for r in rows]);cal=np.load(a.out/f'{m}-calibration-cdf.npz')
        if selection['method']=='band_gate':
            fused=base.copy();band=(base>=4)&(base<8);fused[band]=4+4*expit(scores[band])
        else:fused=zs.fusion_scores(scores,base,vlm_reference=cal['vlm'],base_reference=cal['baseline'])[selection['method']]
        output=json.loads(source.read_text(encoding='utf-8'));changed=frames=0
        for sid,start,stop,_ in rows:
            hit=fused[start:stop]>=selection['threshold'];old=np.asarray(output['raw'][sid]['anomaly'])>=.1;delta=int((hit!=old).sum());changed+=delta;frames+=delta>0
            output['raw'][sid]['anomaly']=np.where(hit,.999,.001).tolist()
        name=f'cand-wp21-{m.lower()}-{selection["method"].replace("_","-")}';cache=a.out/(name+'-cache.json')
        if cache.exists():raise FileExistsError(cache)
        dump(cache,output);np.save(a.out/(name+'-scores.npy'),fused)
        env=os.environ|{'CUDA_VISIBLE_DEVICES':'-1'};args=[sys.executable,'-I',str(REPO/'scripts/pipeline.py'),'reassemble','--root',str(a.root),'--cache',str(cache),'--name',name,'--thr-eo','.5' if m=='EO' else '.1','--thr-ir','.5' if m=='IR' else '.1']
        run=subprocess.run(args,cwd=REPO,env=env,capture_output=True,text=True,encoding='utf-8')
        (a.out/(name+'-reassemble.log')).write_text(run.stdout+'\n'+run.stderr,encoding='utf-8')
        if run.returncode:raise RuntimeError(f'Reassembly/checker exit{run.returncode}, see private log')
        report=json.loads((a.root/'submissions'/name/'summary.json').read_text());summary[name]=report|dict(changed_modules=changed,changed_images=frames,method=selection['method'],source_sha256=sha(source));print(json.dumps(dict(stage='candidate',name=name,counts=report['objects'],sha256=report['sha256'])),flush=True)
    dump(a.out/'candidate-summary.json',summary)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pin','prepare','pilot','full']);p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'));p.add_argument('--out',type=Path,default=Path('D:/aicup-solar/runs/wp21'));p.add_argument('--weights',type=Path,default=Path('D:/aicup-solar/weights'));p.add_argument('--size',choices=['8B','4B'],default='8B');p.add_argument('--side',type=int,default=384);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--prior-gpu-seconds',type=float,default=0);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.out.resolve().is_relative_to(REPO) or a.out.resolve().is_relative_to(Path('D:/aicup-solar/data')):p.error('Private artifacts outside repo and original data required')
    a.out.mkdir(parents=True,exist_ok=True);samples,data=load_rows(a);spec=json.loads(SPEC.read_text());task=json.loads(TASK.read_text())
    bank_files=[a.root.parent/'wp9/banks'/m/name for m in ['IR','EO'] for name in ['rows.npy','groups.npy']]
    bank_hash=hashlib.sha256(json.dumps([sha(f) for f in bank_files]).encode()).hexdigest()
    current=dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dataset_version=task['validation']['dataset_version'],module_bank_sha256=bank_hash,evaluator_sha256=sha(REPO/'src/aicup_solar/official_scoring.py'),manifest_sha256=sha(a.root/'prepared/train.json'),prompts_sha256=hashlib.sha256(json.dumps(task['prompts'],sort_keys=True).encode()).hexdigest(),model_size=a.size,side=a.side,batch=a.batch,
        dependencies={str(f.relative_to(REPO)).replace('\\','/'):sha(f) for f in [Path(__file__),REPO/'src/aicup_solar/zero_shot_vlm.py',REPO/'src/aicup_solar/module_cls.py',REPO/'src/aicup_solar/vlm.py',REPO/'scripts/pipeline.py']})
    if a.action=='pin':
        if (a.out/'identity.json').exists():raise FileExistsError('Existing identity: use new output')
        spec['git_commit']=current['code_commit'];spec['dataset_version']=current['dataset_version'];spec['parameters'].update(side=a.side,batch=a.batch,prior_gpu_seconds=a.prior_gpu_seconds);validate_spec(spec);dump(SPEC,spec);current['spec_sha256']=sha(SPEC);dump(a.out/'identity.json',current);print(json.dumps(dict(pinned=current['code_commit'],module_bank_sha256=bank_hash)));return
    validate_spec(spec)
    if current|dict(spec_sha256=sha(SPEC))!=json.loads((a.out/'identity.json').read_text()):raise ValueError('Code/config/prompts changed since pin')
    if a.action=='prepare':prepare(a,samples,data)
    elif a.action=='pilot':run_pilot(a,data)
    else:full(a,samples,data)


if __name__=='__main__':main()
