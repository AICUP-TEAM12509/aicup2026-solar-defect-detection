"""Serial three-seed, full-budget source baselines; immutable code snapshot."""
import argparse,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_anomaly_screen import freeze_code


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp11'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.output.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Private output must stay outside repository and original data')
    a.output.mkdir(parents=True,exist_ok=True)
    frozen,digest=freeze_code(a.output/'baseline-code')
    logs=a.output/'logs';logs.mkdir(exist_ok=True)
    for modality,groups in [('IR',['G01','G02','G03','G04']),('EO',['G01','G04','G07'])]:
        bank=a.output/'banks'/modality;bank.mkdir(parents=True,exist_ok=True)
        source=Path('D:/aicup-solar/runs/wp9/banks')/modality
        for name in ['x.npy','rows.npy','groups.npy','texts.npy','info.json']:
            target=bank/name
            if not target.exists():os.link(source/name,target)
        for seed in [42,142,242]:
            tag=f'wp11-baseline-s{seed}-v1'
            for validation in ['source']:
                free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                if free<12000:raise RuntimeError(f'GPU occupied ({free} MiB free); no process stopped')
                args=[sys.executable,'-I',str(frozen/'scripts/anomaly_validate.py'),'run','--output',str(a.output),
                      '--modality',modality,'--tag',tag,'--validation',validation,'--seed',str(seed),
                      '--epochs','12','--iters','300','--batch','64','--workers','4']
                log=logs/f'{modality}-{tag}-{validation}.log'
                print(json.dumps(dict(modality=modality,seed=seed,validation=validation,log=str(log))),flush=True)
                with log.open('w',encoding='utf-8') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,env=os.environ|{'AICUP_CODE_SNAPSHOT':digest})
    print('BASELINES COMPLETE',flush=True)


if __name__=='__main__':main()
