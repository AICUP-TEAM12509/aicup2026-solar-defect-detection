"""Numeric-only aggregation of private validation reports."""
import argparse,json,sys
from pathlib import Path
import numpy as np


def aggregate(root,modality,tag):
    source=json.loads((root/f'{modality}-{tag}-source-report.json').read_text())
    proxy=json.loads((root/f'{modality}-{tag}-anonymous70-report.json').read_text())
    if len(source)!=(3 if modality=='EO' else 4) or len(proxy)!=1:raise ValueError('Incomplete validation report')
    keys=['ap','auc','recall_at_precision90']
    return dict(modality=modality,tag=tag,source_macro={k:float(np.mean([r['metrics'][k] for r in source])) for k in keys},
                anonymous70=proxy[0]['metrics'],anonymous_case=proxy[0],source_cases=source)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp9'));p.add_argument('--tags',nargs='+',default=['wp9-base-v1']);p.add_argument('--modalities',nargs='+',choices=['EO','IR'],default=['EO','IR']);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    rows=[aggregate(a.root,m,t) for t in a.tags for m in a.modalities]
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(rows,indent=1),encoding='utf-8');print(json.dumps(rows))


if __name__=='__main__':main()
