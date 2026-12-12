"""Full-budget follow-up using the immutable screen implementation."""
import argparse,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp9'))
    p.add_argument('--modality',choices=['EO','IR'],required=True);p.add_argument('--recipes',nargs='+',choices=['relative','swap','margin005','margin0','strong','efficientnet'],required=True)
    a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    from run_anomaly_screen import freeze_code
    frozen,digest=freeze_code(a.output/'confirm-code-v2');env=os.environ|{'AICUP_CODE_SNAPSHOT':digest}
    for recipe in a.recipes:
        tag=f'wp9-full-{recipe}-v1'
        for validation in ['source','anonymous70']:
            args=[sys.executable,'-I',str(frozen/'scripts/anomaly_validate.py'),'run','--modality',a.modality,'--output',str(a.output),
                  '--recipe',recipe,'--tag',tag,'--epochs','12','--iters','300','--batch','64','--validation',validation]
            log=a.output/'logs'/f'{a.modality}-{tag}-{validation}.log'
            print(json.dumps(dict(modality=a.modality,recipe=recipe,validation=validation,log=str(log))),flush=True)
            with log.open('w',encoding='utf-8') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)


if __name__=='__main__':main()
