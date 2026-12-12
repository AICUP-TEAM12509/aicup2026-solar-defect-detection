"""Serial, resumable classifier comparison on fixed training-only OOF geometry."""
import argparse,json,subprocess,sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aicup_solar import provenance


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp9'))
    p.add_argument('--experiments',nargs='+',required=True,help='MODALITY:tag pairs with completed calibration reports')
    a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    script=Path(__file__).with_name('score_anomaly_geometry.py');repo=script.parents[1]
    if a.root.resolve().is_relative_to(repo) or a.root.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Outputs must stay outside repo and original data')
    for item in a.experiments:
        modality,tag=item.split(':')
        if modality not in ['EO','IR'] or not re.fullmatch('[A-Za-z0-9_-]+',tag):p.error('Invalid modality/tag')
        cal=json.loads((a.root/f'{modality}-{tag}-calibration.json').read_text())
        thresholds=sorted({r['threshold'] for r in cal['transfer']})
        for validation in ['source','anonymous70']:
            report=a.root/'geometry'/f'{modality}-{tag}-{validation}-report.json'
            if report.exists():
                saved=json.loads(report.read_text());provenance.check_artifacts(saved['models'])
                if (saved.get('script_sha256')==provenance.file_sha(script)
                    and saved.get('truth_sha256')==provenance.file_sha(a.root.parent/'wp7/prepared/train.json')
                    and saved.get('geometry_sha256')==provenance.file_sha(a.root.parent/'wp7/pipeline/oof-best.json')
                    and saved.get('scoring_sha256')==provenance.file_sha(repo/'src/aicup_solar/official_scoring.py')
                    and [r['threshold'] for r in saved['rows']]==thresholds):
                    print(json.dumps(dict(modality=modality,tag=tag,validation=validation,status='reused_complete')),flush=True);continue
            log=a.root/'logs'/f'geometry-{modality}-{tag}-{validation}.log'
            print(json.dumps(dict(modality=modality,tag=tag,validation=validation,log=str(log))),flush=True)
            args=[sys.executable,'-I',str(script),'--root',str(a.root),'--modality',modality,'--tag',tag,'--validation',validation,'--thresholds',*[str(t) for t in thresholds]]
            with log.open('w',encoding='utf-8') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
