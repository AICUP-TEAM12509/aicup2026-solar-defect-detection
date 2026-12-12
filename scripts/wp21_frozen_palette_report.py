"""CPU-only WP21 palette comparison at the ORIGINAL training operating points.

No scores/labels/predictions are copied to Git: only aggregate group statistics.
Run after wp21_zero_shot full has exited. This does not alter any candidate.
"""
import argparse
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'))
    parser.add_argument('--out',type=Path,default=Path('D:/aicup-solar/runs/wp21-resume'))
    args=parser.parse_args()
    if not sys.flags.isolated:parser.error('Use python -I')
    runner=runpy.run_path(str(Path(__file__).with_name('wp21_zero_shot.py')))
    summary=json.loads((args.out/'training-summary.json').read_text(encoding='utf-8'))
    samples,data=runner['load_rows'](SimpleNamespace(root=args.root))
    d=data['IR'];scorer=runner['soft_scorer'](samples,d['rows'],'IR')
    original=np.load(args.out/'scores/IR-original.npy')
    palette=np.load(args.out/'scores/IR-palette.npy')
    z0=np.load(args.out/'banks/IR/z-original.npy');zc=np.load(args.out/'banks/IR/z-palette.npy')
    groups={str(g):{samples[int(i)].sample_id for i in d['rows'][d['groups']==g,0]} for g in sorted(set(d['groups']))}
    fused=runner['zs'].fusion_scores(palette,zc,vlm_reference=original,base_reference=z0,gate=True)
    frozen={}
    for name,values in fused.items():
        threshold=summary['results']['IR']['original']['methods'][name]['soft_f1']['threshold']
        hit=values>=threshold
        frozen[name]=dict(threshold=threshold,overall=scorer.score(hit),groups={g:scorer.score(hit,ids) for g,ids in groups.items()})
    payload=dict(note='All palette methods use ORIGINAL training threshold and frozen original CDF. No palette-specific operating point selection; no candidate modification.',methods=frozen)
    runner['dump'](args.out/'palette-frozen-thresholds.json',payload)
    print(json.dumps({name:row['overall']['f1'] for name,row in frozen.items()}))


if __name__=='__main__':main()
