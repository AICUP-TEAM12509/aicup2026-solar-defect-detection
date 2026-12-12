"""WP13 revised CPU recall-first experiment. No cap and no test-set selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse,json,platform,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
import numpy as np
import wp13_blob_recall as common
from aicup_solar import blob_recall as br
from aicup_solar.compute import validate_spec
from aicup_solar.schema import samples_from_json,Instance
from aicup_solar.official_scoring import evaluate

SPEC=REPO/'configs/experiments/linick-wp13-recall-no-cap.json'
TASK=REPO/'collaboration/tasks/linick-wp13-ir-blob-recall.json'


def hits(records,policy=None):
    output=[]
    for r in records:
        choice=policy[r['group']] if policy else dict(key='base',fit=None,gain=0,threshold=8)
        z=br.score(r['features'],choice['key'],choice['fit'],choice['gain'])
        output.append(z>=choice['threshold'])
    return output


def soft(samples,oof,records,selected):
    truth={s.sample_id:[i for i in s.instances if i.label=='hotspot'] for s in samples}
    predicted={};lookup={s.sample_id:s for s in oof}
    for r,h in zip(records,selected,strict=True):
        predicted[r['sample_id']]=[Instance(i.polygon,'hotspot') for i,yes in zip(lookup[r['sample_id']].instances,h,strict=True) if yes]
    result=dict(all=evaluate(truth,predicted)['per_class']['hotspot'],groups={})
    for group in sorted({s.group_id for s in samples}):
        result['groups'][group]=evaluate(truth,predicted,subset=[s.sample_id for s in samples if s.group_id==group])['per_class']['hotspot']
    return result


def identity(a,samples):
    value=common.metadata(a,samples)
    value['dependencies']['scripts/wp13_recall_no_cap.py']=common.sha(__file__)
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pin','run']);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.out.resolve().is_relative_to(REPO) or a.out.resolve().is_relative_to((a.root.parents[1]/'data').resolve()):p.error('Output must be outside repo and original data')
    a.out.mkdir(parents=True,exist_ok=True)
    samples=[s for s in samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8')) if s.metadata['modality']=='IR']
    current=identity(a,samples);spec=json.loads(SPEC.read_text())
    if a.action=='pin':
        spec.update(git_commit=current['code_commit'],dataset_version=current['dataset_version']);validate_spec(spec);common.dump(SPEC,spec)
        current['spec_sha256']=common.sha(SPEC);common.dump(a.out/'identity.json',current)
        task=json.loads(TASK.read_text());task['validation']={k:current[k] for k in ['dataset_version','split_sha256','evaluator_version']};task['revision']+=1;task['updated_at']=datetime.now(timezone.utc).isoformat();common.dump(TASK,task)
        print(json.dumps(dict(pinned=current['code_commit'],spec_sha256=current['spec_sha256'])));return
    validate_spec(spec);saved=json.loads((a.out/'identity.json').read_text())
    if current|dict(spec_sha256=common.sha(SPEC))!=saved:raise ValueError('Inputs/source/spec changed after pin')
    start=time.perf_counter()
    data=common.extract_all(samples,True,a.out/'gt-features.json',a.workers);gray=data['gray'];groups=sorted({r['group'] for r in gray})
    policy={};audit={}
    for g in groups:
        policy[g],audit[g]=br.select_recall(gray,g,spec)
        print(json.dumps(dict(stage='selected',held=g,choice={k:v for k,v in policy[g].items() if k!='training'})),flush=True)
    common.dump(a.out/'policy.json',policy);common.dump(a.out/'training-search.json',audit)
    crossfit={g:dict(key='base',gain=0,threshold=8,fit=br.fallback(gray,[t for t in groups if t!=g],'base')) for g in groups}
    results={mode:dict(original=common.summarize_hits(records,hits(records)),crossfit_z8=common.summarize_hits(records,hits(records,crossfit)),improved=common.summarize_hits(records,hits(records,policy))) for mode,records in data.items()}
    ref=results['gray']['original'];new=results['gray']['improved'];p=spec['parameters'];accept=p['acceptance']
    gates=dict(f1=new['all']['f1']>=ref['all']['f1']+accept['minimum_f1_gain'],recall=new['all']['recall']>ref['all']['recall'],precision_and_group_guards=br.recall_guards(new,ref,p),recolour=all(new['all']['f1']-results[m]['improved']['all']['f1']<=accept['max_recolour_f1_drop'] for m in p['recolour']))
    # Final deployment policy, only relevant if the independently held-group gates pass.
    final,_=br.select_recall(gray,'__deployment__',spec);common.dump(a.out/'deployment-policy.json',final)
    soft_result=None;oof_count=None
    path=a.root/'pipeline/oof-best.json'
    if path.exists():
        oof=[s for s in samples_from_json(path.read_text(encoding='utf-8')) if s.metadata['modality']=='IR'];truth={s.sample_id:s for s in samples}
        if len(oof)!=len(truth) or {s.sample_id for s in oof}!=set(truth):raise ValueError('OOF coverage mismatch')
        for s in oof:
            t=truth[s.sample_id]
            if (s.size,s.group_id,s.images)!=(t.size,t.group_id,t.images):raise ValueError('OOF source mismatch')
        features=common.extract_all([s for s in oof if s.instances],False,a.out/'oof-features.json',a.workers)['gray']
        soft_result={mode:soft(samples,oof,features,hits(features,policy if mode=='improved' else None)) for mode in ['original','improved']}
        oof_count=sum(len(s.instances) for s in oof)
    for path,digest in saved['dependencies'].items():
        if common.sha(REPO/path)!=digest:raise ValueError('Source changed during run')
    result=dict(identity=saved,results=results,gates=gates,accepted=all(gates.values()),soft_iou=soft_result,oof_modules=oof_count,policy={g:{k:v for k,v in v.items() if k!='training'} for g,v in policy.items()},deployment={k:v for k,v in final.items() if k!='training'},seconds=time.perf_counter()-start,hardware=platform.platform()+' CPU-only')
    common.dump(a.out/'summary.json',result)
    print(json.dumps(dict(accepted=result['accepted'],gates=gates,gray=results['gray'],seconds=result['seconds'])),flush=True)


if __name__=='__main__':main()
