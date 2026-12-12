import sys
from pathlib import Path
REPO=Path('C:/Users/李尼克/Desktop/testapp/aicup-solar'); sys.path.insert(0,str(REPO/'src'))
from aicup_solar.schema import samples_from_json
from aicup_solar.official_scoring import class_image
from aicup_solar.merge_split import split_merged
P={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/pipeline/oof-best.json').read_text(encoding='utf-8'))}
T={s.sample_id:s for s in samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))}
O=lambda x: type('o',(),{'polygon':x})()
for kw in [dict(min_modules=8), dict(min_modules=12), dict(min_modules=16)]:
    tot={m:dict(gt=0,pred=0,r=0.,s=0.,n=0) for m in ('EO','IR')}
    for k,t in T.items():
        if k not in P: continue
        m=t.metadata['modality']; g=[i.polygon for i in t.instances]; p0=[i.polygon for i in P[k].instances]
        p,src=split_merged(p0,**kw)
        v=class_image([O(x) for x in g],[O(x) for x in p]); d=tot[m]
        d['gt']+=len(g); d['pred']+=len(p); d['r']+=v['recall'].sum(); d['s']+=v['precision'].sum(); d['n']+=len(p)-len(p0)
    line=str(kw)+': '
    for m,d in tot.items():
        R=d['r']/d['gt']; Pr=d['s']/d['pred']; line+=f"{m} F1 {2*R*Pr/(R+Pr):.4f} (+{d['n']}) "
    print(line,flush=True)
