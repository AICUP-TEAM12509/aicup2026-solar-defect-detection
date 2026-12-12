"""Full-budget confirmation uses exactly the chosen screen's frozen code/data."""
import argparse,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp10'));p.add_argument('--modality',choices=['EO','IR'],required=True)
    p.add_argument('--recipe',choices=['r25','r50','r75','only'],required=True);p.add_argument('--revision',choices=['v1','v2'],default='v2');a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    from run_anomaly_screen import freeze_code
    frozen,digest=freeze_code(a.output/('screen-code-'+a.revision),['generated_validate.py','module_cls.py','module_split.py'])
    ratio=dict(r25=.25,r50=.5,r75=.75,only=1)[a.recipe];tag=f'wp10-full-{a.recipe}-{a.revision}'
    for validation in ['source','anonymous70']:
        args=[sys.executable,'-I',str(frozen/'scripts/generated_validate.py'),'--output',str(a.output),'--modality',a.modality,
              '--ratio',str(ratio),'--tag',tag,'--validation',validation,'--epochs','12','--iters','300','--batch','64']
        if a.recipe=='only':args.append('--synthetic-only')
        if a.revision!='v1':args.extend(['--generation-version',a.revision])
        log=a.output/'logs'/f'{a.modality}-{tag}-{validation}.log'
        print(json.dumps(dict(modality=a.modality,tag=tag,validation=validation,log=str(log))),flush=True)
        with log.open('w',encoding='utf-8') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,env=os.environ|{'AICUP_CODE_SNAPSHOT':digest})


if __name__=='__main__':main()
