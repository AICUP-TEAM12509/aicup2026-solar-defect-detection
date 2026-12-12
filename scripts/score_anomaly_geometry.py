"""Score classifiers on existing OOF module quads, not ideal GT crops."""
import argparse,json,sys,re
from dataclasses import replace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from aicup_solar.schema import samples_from_json,samples_to_json,Instance
from aicup_solar.anomaly_validation import source_splits,ordered_split
from aicup_solar.official_scoring import evaluate
from aicup_solar import module_cls as mc,module_split as ms,provenance
from module_cls import predict
from pipeline import classifier_crops


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp9'));p.add_argument('--modality',choices=['EO','IR'],required=True);p.add_argument('--tag',required=True);p.add_argument('--validation',choices=['source','anonymous70'],default='source');p.add_argument('--thresholds',type=float,nargs='+',required=True);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if not re.fullmatch('[A-Za-z0-9_-]+',a.tag):p.error('Invalid tag')
    if a.root.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.root.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Outputs must stay outside repo and original data')
    if not all(0<=t<=1 for t in a.thresholds):p.error('Threshold outside [0,1]')
    base=a.root.parent/'wp7';geometry_path=base/'pipeline/oof-best.json'
    truth=samples_from_json((base/'prepared/train.json').read_text(encoding='utf-8'))
    geometry={s.sample_id:s for s in samples_from_json(geometry_path.read_text(encoding='utf-8'))}
    raw=[];sources=[]
    if a.validation=='source':cases=source_splits(truth,a.modality)
    else:
        tr,va=ordered_split(truth,a.modality,allow_anonymous_proxy=True);cases=[('anonymous70',tr,va)]
    for name,tr,va in cases:
        path=a.root/'models'/f'{a.modality}-{a.tag}-{a.validation}-{name}.pt'
        sources.extend(provenance.artifacts([path]));state=torch.load(path,map_location='cpu',weights_only=True);identity=state['identity']
        if a.validation=='source' and any(truth[i].group_id in identity['train_groups'] for i in va):raise ValueError('Source group leakage')
        if identity['validation']!=a.validation or identity['case']!=name or identity['bank']['manifest_sha']!=provenance.file_sha(base/'prepared/train.json'):raise ValueError('Validation identity mismatch')
        if identity.get('task','binary')!='binary':raise ValueError('Binary classifier required')
        model=mc.ModuleNet(pretrained=False,arch=identity['arch']).cuda().eval();model.load_state_dict(state['model'])
        info=identity['bank'];relative=identity.get('recipe')=='relative'
        for i in va:
            actual=truth[i];sample=geometry[actual.sample_id]
            if not sample.instances:raw.append(replace(sample,instances=[]));continue
            view=mc.classifier_view(ms.read_rgb(sample.images['image'].uri),a.modality)
            points=[np.array(x.polygon.exterior.coords[:-1]) for x in sample.instances]
            crops=classifier_crops(view,points,tuple(info['size']),info['margin'],relative)
            values=predict(model,crops)  # identical per-image batching to pipeline
            raw.append(replace(sample,instances=[Instance(x.polygon,confidence=float(v)) for x,v in zip(sample.instances,values)]))
            if len(raw)%100==0:print(json.dumps(dict(stage='geometry_inference',modality=a.modality,case=name,images=len(raw))),flush=True)
        del model;torch.cuda.empty_cache()
    label='crack' if a.modality=='EO' else 'hotspot';keys={s.sample_id for s in raw};gt=[s for s in truth if s.sample_id in keys]
    rows=[]
    for threshold in a.thresholds:
        pred=[replace(s,instances=[replace(x,label=label if x.confidence>=threshold else 'solar_panel') for x in s.instances]) for s in raw]
        score=evaluate(gt,pred)['per_class']
        rows.append(dict(threshold=threshold,anomaly=score[label],normal=score['solar_panel']))
    provenance.check_artifacts(sources)
    out=a.root/'geometry';out.mkdir(exist_ok=True)
    (out/f'{a.modality}-{a.tag}-{a.validation}-raw.json').write_text(samples_to_json(raw),encoding='utf-8')
    report=dict(modality=a.modality,tag=a.tag,validation=a.validation,images=len(raw),geometry_sha256=provenance.file_sha(geometry_path),
                truth_sha256=provenance.file_sha(base/'prepared/train.json'),script_sha256=provenance.file_sha(__file__),
                scoring_sha256=provenance.file_sha(Path(__file__).resolve().parents[1]/'src/aicup_solar/official_scoring.py'),models=sources,rows=rows,
                note='Training-only validation images; existing group-OOF geometry, not full three-class/global score')
    (out/f'{a.modality}-{a.tag}-{a.validation}-report.json').write_text(json.dumps(report,indent=1),encoding='utf-8');print(json.dumps(report))


if __name__=='__main__':main()
