"""CPU-only positive EO prior experiments with both modalities source held out."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from aicup_solar import provenance
from aicup_solar.schema import samples_from_json
from aicup_solar.anomaly_validation import source_splits,ordered_split,binary_metrics
from aicup_solar.cross_modal import layout_matches,noisy_or_prior


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp9'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.root.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.root.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Outputs must stay outside repo and original data')
    manifest=a.root.parent/'wp7/prepared/train.json';samples=samples_from_json(manifest.read_text(encoding='utf-8'));manifest_sha=provenance.file_sha(manifest)
    banks={m:np.load(a.root/'banks'/m/'rows.npy') for m in ['EO','IR']};artifacts=[];cache={}
    def load(modality,tag,validation,group):
        key=(modality,tag,validation,group)
        if key in cache:return cache[key]
        if validation=='source':_,tr,va=source_splits(samples,modality,[group])[0]
        else:tr,va=ordered_split(samples,modality,allow_anonymous_proxy=True)
        prefix=a.root/'models'/f'{modality}-{tag}-{validation}-{group}'
        weight=prefix.with_suffix('.pt');pred=prefix.with_suffix('.predictions.npz')
        identity=torch.load(weight,map_location='cpu',weights_only=True)['identity']
        if identity['bank']['manifest_sha']!=manifest_sha or identity['validation']!=validation or identity['case']!=group:raise ValueError('Checkpoint validation identity mismatch')
        if identity['train_groups']!=sorted({samples[i].group_id for i in tr}):raise ValueError('Cross-modal training group leakage')
        if identity.get('task','binary')!='binary':raise ValueError('Anomaly probabilities required')
        with np.load(pred) as z:rows=z['rows'];y=z['y'];prob=z['p']
        expected=np.flatnonzero(np.isin(banks[modality][:,0],va))
        if not np.array_equal(rows,expected) or not np.array_equal(y,banks[modality][rows,2]):raise ValueError('Validation prediction rows mismatch')
        artifacts.extend(provenance.artifacts([weight,pred]));cache[key]=(rows,y,prob)
        return cache[key]
    frames={}
    for i,s in enumerate(samples):frames.setdefault(s.metadata['frame_id'],{})[s.metadata['modality']]=i
    output=[]
    for target_tag in ['wp9-base-v1','wp9-full-relative-v1']:
        for distance in [.03,.05,.1]:
            cases=[]
            for validation,groups in [('source',['G01','G02','G03','G04']),('anonymous70',['anonymous70'])]:
                for group in groups:
                    eo_tag='wp9-cross-swap-v1' if validation=='source' and group in ['G02','G03'] else 'wp9-full-swap-v1'
                    er,ey,ep=load('EO',eo_tag,validation,group);ir,y,prob=load('IR',target_tag,validation,group)
                    evalues={(int(i),int(j)):float(value) for (i,j,_),value in zip(banks['EO'][er],ep)}
                    positions={(int(i),int(j)):k for k,(i,j,_) in enumerate(banks['IR'][ir])};prior=np.zeros(len(ir));matched=0
                    for index in np.unique(banks['IR'][ir,0]):
                        sample=samples[int(index)];other=frames[sample.metadata['frame_id']]['EO']
                        for i,j,d in layout_matches([x.polygon for x in samples[other].instances],[x.polygon for x in sample.instances],distance):
                            prior[positions[(int(index),j)]]=evalues[(other,i)];matched+=1
                    cases.append((validation,group,y,prob,prior,matched))
            for alpha in [0,.001,.01,.1,.5,1.]:
                measured=[]
                for validation,group,y,prob,prior,matched in cases:
                    metrics=binary_metrics(y,noisy_or_prior(prob,prior,alpha))
                    if alpha==0 and metrics!=binary_metrics(y,prob):raise ValueError('Alpha-zero baseline changed')
                    measured.append(dict(validation=validation,case=group,matched_modules=matched,metrics=metrics))
                source=[x['metrics'] for x in measured if x['validation']=='source'];proxy=[x['metrics'] for x in measured if x['validation']=='anonymous70'][0]
                output.append(dict(target_tag=target_tag,distance=distance,alpha=alpha,source_macro={m:float(np.mean([x[m] for x in source])) for m in ['ap','auc','recall_at_precision90']},anonymous70=proxy,cases=measured))
    provenance.check_artifacts(artifacts)
    result=dict(method='positive EO noisy-OR prior; mutual-nearest layout matching without class labels; unmatched prior zero',rows=output,
                artifacts=list({json.dumps(x,sort_keys=True):x for x in artifacts}.values()),note='GT module geometry from training-only validation. Approximate correspondence; no deployment fusion enabled.')
    (a.root/'cross-modal-validation.json').write_text(json.dumps(result,indent=1),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
