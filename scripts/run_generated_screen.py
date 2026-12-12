"""WP10: one GPU task at a time, frozen implementation, resumable model files."""
import argparse,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp10'));p.add_argument('--modalities',nargs='+',choices=['IR','EO'],default=['IR','EO'])
    p.add_argument('--revision',choices=['v1','v2'],default='v1');p.add_argument('--recipes',nargs='+',choices=['r0','r25','r50','r75','only'],default=['r0','r25','r50','r75','only']);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    from run_anomaly_screen import freeze_code
    frozen,digest=freeze_code(a.output/('screen-code-'+a.revision),['generated_validate.py','module_cls.py','module_split.py'])
    logs=a.output/'logs';logs.mkdir(exist_ok=True);env=os.environ|{'AICUP_CODE_SNAPSHOT':digest}
    for modality in a.modalities:
        for name,ratio,only in [('r0',0,False),('r25',.25,False),('r50',.5,False),('r75',.75,False),('only',1,True)]:
            if name not in a.recipes:continue
            for validation in ['source','anonymous70']:
                tag=f'wp10-screen-{name}-{a.revision}';log=logs/f'{modality}-{tag}-{validation}.log'
                args=[sys.executable,'-I',str(frozen/'scripts/generated_validate.py'),'--modality',modality,'--output',str(a.output),
                      '--tag',tag,'--ratio',str(ratio),'--validation',validation,'--epochs','3','--iters','100','--batch','64']
                if only:args.append('--synthetic-only')
                if a.revision!='v1':args.extend(['--generation-version',a.revision])
                print(json.dumps(dict(modality=modality,tag=tag,validation=validation,log=str(log))),flush=True)
                with log.open('w',encoding='utf-8') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
                print(json.dumps(dict(modality=modality,tag=tag,validation=validation,status='complete')),flush=True)


if __name__=='__main__':main()
