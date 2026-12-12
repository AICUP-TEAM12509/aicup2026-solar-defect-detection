"""CPU-only threshold comparison of completed, training-only validation cases."""
import argparse,json,sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from aicup_solar.anomaly_calibration import summary,compromise,curve


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp9'));p.add_argument('--modality',required=True,choices=['EO','IR']);p.add_argument('--tag',required=True);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if not re.fullmatch('[A-Za-z0-9_-]+',a.tag):p.error('Invalid tag')
    if a.root.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.root.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Outputs must stay outside repo and original data')
    source=[];cases=[]
    for path in sorted((a.root/'models').glob(f'{a.modality}-{a.tag}-source-*.predictions.npz')):
        with np.load(path) as z:y=z['y'];prob=z['p']
        source.append((y,prob));cases.append(dict(case=path.stem,**summary(y,prob)))
    if len(source)!=(3 if a.modality=='EO' else 4):raise ValueError('Incomplete source validation')
    with np.load(a.root/'models'/f'{a.modality}-{a.tag}-anonymous70-anonymous70.predictions.npz') as z:py=z['y'];pp=z['p']
    y=np.concatenate([s[0] for s in source]);prob=np.concatenate([s[1] for s in source])
    result=dict(modality=a.modality,tag=a.tag,source=summary(y,prob),anonymous70=summary(py,pp),cases=cases,
                compromise=compromise(y,prob,py,pp),note='Threshold selection/reporting diagnostics, not independent nested performance estimates')
    thresholds=[.5,.3,.2,.1,.05,.02,result['source']['best_f1']['threshold'],result['anonymous70']['best_f1']['threshold'],result['compromise']['threshold'],result['compromise']['balanced']['threshold']]
    result['transfer']=[]
    for t in sorted(set(thresholds)):
        row=dict(threshold=t)
        for name,ys,ps in [('source',y,prob),('anonymous70',py,pp)]:
            row[name]={k:float(v[0]) for k,v in curve(ys,ps,[t]).items()}
        result['transfer'].append(row)
    result['best_threshold_absolute_gap']=abs(result['source']['best_f1']['threshold']-result['anonymous70']['best_f1']['threshold'])
    path=a.root/f'{a.modality}-{a.tag}-calibration.json';path.write_text(json.dumps(result,indent=1),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
