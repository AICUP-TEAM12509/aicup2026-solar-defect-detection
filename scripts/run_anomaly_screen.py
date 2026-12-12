"""Serial GPU experiment grid. Interrupted grids reuse only matching weights."""
import argparse,json,subprocess,sys,hashlib,os
from pathlib import Path


def freeze_code(output,script_names=None):
    repo=Path(__file__).resolve().parents[1]
    if output.resolve().is_relative_to(repo) or output.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):
        raise ValueError('Private outputs must stay outside repo and original data')
    manifest=output/'screen-code.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text());root=Path(saved['root'])
        for name,digest in saved['files'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('Immutable experiment code was modified')
        return root,saved['sha256']
    paths=list((repo/'src/aicup_solar').glob('*.py'))+[repo/'scripts'/name for name in (script_names or ['anomaly_validate.py','module_cls.py','module_split.py'])]
    files={p.relative_to(repo).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();root=output/'code'/digest
    for name,expected in files.items():
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);payload=(repo/name).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError('Source changed during snapshot')
        if target.exists() and target.read_bytes()!=payload:raise ValueError('Snapshot collision')
        target.write_bytes(payload)
    manifest.write_text(json.dumps(dict(root=str(root),sha256=digest,files=files),indent=1),encoding='utf-8')
    return root,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp9'))
    p.add_argument('--modalities',nargs='+',default=['IR','EO'],choices=['IR','EO'])
    p.add_argument('--recipes',nargs='+',choices=['baseline','relative','swap','margin005','margin0','strong','efficientnet'],default=['baseline','relative','swap','margin005','margin0','strong','efficientnet'])
    a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.output.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Private outputs must stay outside repo and original data')
    a.output.mkdir(parents=True,exist_ok=True)
    frozen,code_sha=freeze_code(a.output)
    script=frozen/'scripts/anomaly_validate.py';logs=a.output/'logs';logs.mkdir(parents=True,exist_ok=True)
    env=os.environ|{'AICUP_CODE_SNAPSHOT':code_sha}
    for modality in a.modalities:
        for recipe in a.recipes:
            tag=f'wp9-screen3-{recipe}-v1'
            common=[sys.executable,'-I',str(script),'--modality',modality,'--output',str(a.output),'--recipe',recipe,'--tag',tag,'--epochs','3','--iters','100','--batch','64','--paired-sampler']
            subprocess.run(common+['prepare'],check=True,env=env)
            for validation in ['source','anonymous70']:
                path=logs/f'{modality}-{tag}-{validation}.log'
                print(json.dumps(dict(modality=modality,recipe=recipe,validation=validation,log=str(path))),flush=True)
                with path.open('w',encoding='utf-8') as f:
                    subprocess.run(common+['run','--validation',validation],stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
                print(json.dumps(dict(modality=modality,recipe=recipe,validation=validation,status='complete')),flush=True)


if __name__=='__main__':main()
