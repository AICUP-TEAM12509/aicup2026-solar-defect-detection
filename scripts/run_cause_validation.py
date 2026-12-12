"""Corrected-label IR cause validation and a separate all-data refit."""
import argparse,json,os,subprocess,sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp9'))
    p.add_argument('--tag',default='wp9-cause-corrected-v1');p.add_argument('--recipe',choices=['baseline','relative','swap','margin005','margin0','strong','efficientnet'],default='baseline')
    a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if not re.fullmatch('[A-Za-z0-9_-]+',a.tag):p.error('Invalid tag')
    from run_anomaly_screen import freeze_code
    frozen,digest=freeze_code(a.output/'cause-code-v1');env=os.environ|{'AICUP_CODE_SNAPSHOT':digest}
    for validation in ['source','anonymous70','final']:
        args=[sys.executable,'-I',str(frozen/'scripts/anomaly_validate.py'),'run','--modality','IR','--output',str(a.output),
              '--task','cause','--recipe',a.recipe,'--tag',a.tag,'--epochs','12','--iters','300','--batch','64','--validation',validation]
        log=a.output/'logs'/f'IR-{a.tag}-{validation}.log'
        print(json.dumps(dict(validation=validation,log=str(log))),flush=True)
        with log.open('w',encoding='utf-8') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)


if __name__=='__main__':main()
