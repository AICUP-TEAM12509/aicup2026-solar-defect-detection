"""Outer source validation; fusion weights see training rows only."""
import argparse,json,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,torch
from aicup_solar import provenance,module_cls as mc
from aicup_solar.schema import samples_from_json
from aicup_solar.anomaly_validation import source_splits,ordered_split,binary_metrics
from aicup_solar.crop_bank import IndexedBank
from aicup_solar.relative_thermal import heat_probability,fuse_probability,training_weight
from module_cls import predict


def main():
    p=argparse.ArgumentParser();p.add_argument('--features',type=Path,default=Path('D:/aicup-solar/runs/wp10/thermal'));p.add_argument('--model-root',type=Path,default=Path('D:/aicup-solar/runs/wp9'));p.add_argument('--tag',default='wp9-base-v1')
    p.add_argument('--score-type',choices=['bright','contrast','contrast-mean'],default='bright');a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    import re
    if not re.fullmatch('[A-Za-z0-9_-]+',a.tag):p.error('Invalid tag')
    if a.features.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.features.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Private output required')
    manifest=Path('D:/aicup-solar/runs/wp7/prepared/train.json');samples=samples_from_json(manifest.read_text(encoding='utf-8'));bank=Path('D:/aicup-solar/runs/wp9/banks/IR');rows=np.load(bank/'rows.npy');labels=rows[:,2]
    info=json.loads((a.features/'info.json').read_text())
    if info['identity']['manifest_sha256']!=provenance.file_sha(manifest) or info['identity']['rows_sha256']!=provenance.file_sha(bank/'rows.npy'):raise ValueError('Thermal cache manifest mismatch')
    for name,digest in info['files'].items():
        if provenance.file_sha(a.features/name)!=digest:raise ValueError('Thermal cache changed')
    data={}
    for mode in ['gray','hot','inferno']:
        with np.load(a.features/f'{mode}-features.npz') as z:data[mode]={k:z[k] for k in z.files}
    if a.score_type!='bright':
        from aicup_solar.thermal_contrast import contrast_heat
        for mode in data:
            for index in np.unique(rows[:,0]):
                selected=np.flatnonzero(rows[:,0]==index)
                data[mode]['score'][selected]=contrast_heat(data[mode]['features'][selected],include_mean=a.score_type=='contrast-mean')
    tr,va=ordered_split(samples,'IR',allow_anonymous_proxy=True)
    cases=[('source',g,t,v) for g,t,v in source_splits(samples,'IR')]+[('anonymous70','anonymous70',tr,va)]
    output=[];artifacts=[];cache=a.features/'probabilities';cache.mkdir(exist_ok=True)
    for validation,name,train,val in cases:
        train=np.flatnonzero(np.isin(rows[:,0],train));val=np.flatnonzero(np.isin(rows[:,0],val))
        path=a.model_root/'models'/f'IR-{a.tag}-{validation}-{name}.pt';digest=provenance.file_sha(path)
        state=torch.load(path,map_location='cpu',weights_only=True);identity=state['identity']
        if identity.get('task','binary')!='binary' or identity['case']!=name or identity['validation']!=validation:raise ValueError('Wrong classifier validation checkpoint')
        if validation=='source' and name in identity['train_groups']:raise ValueError('Held source leaked into classifier')
        if identity.get('bank',{}).get('manifest_sha')!=provenance.file_sha(manifest):raise ValueError('Classifier training manifest changed')
        model=None;probabilities={}
        for mode in ['gray','hot','inferno']:
            indices=np.arange(len(rows)) if mode=='gray' else val
            crop=bank/'x.npy' if mode=='gray' else a.features/f'{mode}-crops.npy'
            location=cache/f'{path.stem}-{mode}.npz'
            valid_cache=False
            if location.exists():
                with np.load(location) as z:
                    if str(z['model_sha256'])==digest and np.array_equal(z['rows'],indices):values=z['p'];valid_cache=True
            if not valid_cache:
                if model is None:
                    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                    if free<12000:raise RuntimeError(f'GPU occupied: {free} MiB free; no processes stopped')
                    model=mc.ModuleNet(pretrained=False,arch=identity['arch']).cuda().eval();model.load_state_dict(state['model'])
                values=predict(model,IndexedBank(crop,indices),batch=128)
                np.savez(location,rows=indices,p=values,model_sha256=digest)
            probabilities[mode]=values
        weight,weight_curve=training_weight(probabilities['gray'],data['gray']['score'],labels,train,data['gray']['usable'])
        artifacts.extend(provenance.artifacts([path]))
        for mode in ['gray','hot','inferno']:
            d=data[mode];pval=probabilities[mode][val] if mode=='gray' else probabilities[mode]
            valid=d['valid'][val];usable=d['usable'][val];heat=d['score'][val];fused=fuse_probability(pval,heat,weight);fused[~usable]=pval[~usable]
            measured=dict(classifier=binary_metrics(labels[val],pval),fusion=binary_metrics(labels[val],fused))
            deploy=fuse_probability(pval,heat,1);deploy[~usable]=pval[~usable];measured['rule_deploy']=binary_metrics(labels[val],deploy)
            measured['rule']=binary_metrics(labels[val][valid],heat_probability(heat[valid]))
            for i,key in enumerate(['mean','p95','area']):measured['rule_'+key]=binary_metrics(labels[val][valid],heat_probability(np.clip(d['z'][val, i][valid],0,20)))
            output.append(dict(validation=validation,case=name,mode=mode,modules=len(val),valid_modules=int(valid.sum()),usable_modules=int(usable.sum()),weight=weight,
                               metrics=measured,weight_training_rows=len(train),weight_training_curve=weight_curve,
                               calibration_note='Outer classifier on its training rows (in-sample), conservative tied weights; outer source labels not used'))
        print(json.dumps(dict(stage='relative_validation',validation=validation,case=name,weight=weight)),flush=True)
        del model,state;torch.cuda.empty_cache()
    provenance.check_artifacts(artifacts)
    result=dict(tag=a.tag,score_type=a.score_type,rows=output,artifacts=artifacts,feature_identity=info['identity'],
                nonmonotonic_note='Artificial turbo cases flagged in palette-audit; excluded from rule evaluation, no turbo classifier inference benchmark')
    suffix='' if a.score_type=='bright' else '-'+a.score_type
    (a.features/f'{a.tag}{suffix}-validation.json').write_text(json.dumps(result,indent=1),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
