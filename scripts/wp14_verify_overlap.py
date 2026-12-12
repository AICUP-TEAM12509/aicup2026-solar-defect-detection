"""Module-decision overlap audit from private probability caches, CPU only."""
import argparse,json,sys
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('D:/aicup-solar/runs/wp14'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    s=json.loads((a.out/'stage1-summary.json').read_text());result={}
    for mode in ['gray','INFERNO','MAGMA','HOT']:
        z=np.load(a.out/'banks'/('oof-'+mode)/'z.npy');main=np.zeros(len(z),bool);reference=np.zeros(len(z),bool);covered=np.zeros(len(z),bool)
        for fold in s['folds']:
            k=fold['fold'];pred=np.load(a.out/'models'/f'wp14-relative_palette-outer{k}-s{42+k}-v1.npz')[mode]
            current=np.load(a.out/'models'/f'wp14-current-wp7-fold{k}-probabilities.npz')[mode]
            take=np.isfinite(pred)
            if np.any(covered&take):raise ValueError('Overlapping outer predictions')
            if not np.array_equal(take,np.isfinite(current)):raise ValueError('Different cache coverage')
            main[take]=(pred[take]>=fold['thresholds']['relative_palette_blob8']['value'])|(z[take]>=8)
            reference[take]=(current[take]>=.5)|(z[take]>=8);covered|=take
        if not covered.all():raise ValueError('Incomplete OOF probability coverage')
        result[mode]=dict(modules=len(z),main_vs_current_union_changed=int((main!=reference).sum()),main_new_beyond_blob8=int((main&~(z>=8)).sum()))
    (a.out/'decision-overlap.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
