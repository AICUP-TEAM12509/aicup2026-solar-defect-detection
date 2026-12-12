"""Exclude IR anomaly groups from EO even when those groups contain no crack."""
import argparse,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp9'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    from run_anomaly_screen import freeze_code
    frozen,digest=freeze_code(a.output/'cross-code-v1')
    args=[sys.executable,'-I',str(frozen/'scripts/anomaly_validate.py'),'run','--modality','EO','--output',str(a.output),
          '--source-groups','G02','G03','--recipe','swap','--tag','wp9-cross-swap-v1','--epochs','12','--iters','300','--batch','64']
    subprocess.run(args,check=True,env=os.environ|{'AICUP_CODE_SNAPSHOT':digest})


if __name__=='__main__':main()
