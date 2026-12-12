"""CPU: search every cached probability breakpoint using exact official TIoU."""
import argparse,json,sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from aicup_solar import provenance
from aicup_solar.schema import samples_from_json
from aicup_solar.location_thresholds import location_curve


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp9'));p.add_argument('--modality',choices=['EO','IR'],required=True);p.add_argument('--tag',required=True);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if not re.fullmatch('[A-Za-z0-9_-]+',a.tag):p.error('Invalid tag')
    if a.root.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.root.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Outputs must stay outside repo and original data')
    base=a.root.parent/'wp7';truth=samples_from_json((base/'prepared/train.json').read_text(encoding='utf-8'));folder=a.root/'geometry'
    data={};reports={};inputs=[];candidates=[0.,1.]
    for validation in ['source','anonymous70']:
        prefix=folder/f'{a.modality}-{a.tag}-{validation}'
        path=prefix.with_name(prefix.name+'-raw.json');report=json.loads(prefix.with_name(prefix.name+'-report.json').read_text())
        provenance.check_artifacts(report['models'])
        if report['truth_sha256']!=provenance.file_sha(base/'prepared/train.json') or report['geometry_sha256']!=provenance.file_sha(base/'pipeline/oof-best.json'):raise ValueError('Validation input changed')
        data[validation]=samples_from_json(path.read_text(encoding='utf-8'));reports[validation]=report
        inputs.extend(provenance.artifacts([path]));candidates.extend(x.confidence for s in data[validation] for x in s.instances)
        candidates.extend(r['threshold'] for r in report['rows'])
    thresholds=np.unique(candidates);curves={};max_error=0.
    for validation,pred in data.items():
        ids={s.sample_id for s in pred};gt=[s for s in truth if s.sample_id in ids]
        curve=location_curve(gt,pred,'crack' if a.modality=='EO' else 'hotspot',thresholds);curves[validation]=curve
        for row in reports[validation]['rows']:
            k=int(np.searchsorted(thresholds,row['threshold']))
            for cls in ['anomaly','normal']:
                for metric in ['pred','recall','precision','f1']:
                    max_error=max(max_error,abs(float(curve[cls][metric][k])-row[cls][metric]))
    if max_error>1e-10:raise ValueError(f'Prefix curve differs from official scorer: {max_error}')
    objectives={k:(v['anomaly']['f1']+v['normal']['f1'])/2 for k,v in curves.items()}
    def last_best(values):return int(np.flatnonzero(values>=values.max()-1e-12)[-1])
    def record(index):
        result=dict(threshold=float(thresholds[index]))
        for validation,curve in curves.items():
            result[validation]=dict(objective=float(objectives[validation][index]))
            for cls in ['anomaly','normal']:
                result[validation][cls]=dict(gt=curve[cls]['gt'],**{m:float(curve[cls][m][index]) for m in ['pred','precision','recall','f1']})
        return result
    selected={k:record(last_best(v)) for k,v in objectives.items()}
    selected['compromise']=record(last_best(np.minimum(*objectives.values())))
    result=dict(modality=a.modality,tag=a.tag,candidates=len(thresholds),selected=selected,grid_agreement_max_abs_error=max_error,
                objective='mean of official anomaly and normal TIoU within one modality; maximize worst validation regime for compromise',
                note='Thresholds and model choices selected on these validation sets; descriptive, not independent nested estimates',inputs=inputs,
                models={k:v['models'] for k,v in reports.items()},geometry_sha256=reports['source']['geometry_sha256'],truth_sha256=reports['source']['truth_sha256'],
                implementation={name:provenance.file_sha(Path(__file__).resolve().parents[1]/name) for name in ['scripts/optimize_anomaly_geometry.py','src/aicup_solar/location_thresholds.py','src/aicup_solar/official_scoring.py']})
    path=folder/f'{a.modality}-{a.tag}-optimized.json';path.write_text(json.dumps(result,indent=1),encoding='utf-8')
    np.savez(path.with_suffix('.npz'),thresholds=thresholds,**{f'{v}_{cls}_{m}':curves[v][cls][m] for v in curves for cls in ['anomaly','normal'] for m in ['pred','precision','recall','f1']})
    print(json.dumps(result))


if __name__=='__main__':main()
