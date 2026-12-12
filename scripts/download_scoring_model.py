"""Download only public BERT model assets to the data disk; no private inputs."""
import argparse,hashlib,json,os,time
from pathlib import Path
import requests


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/weights/bert-base-chinese'));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    info=requests.get('https://huggingface.co/api/models/bert-base-chinese',timeout=60);info.raise_for_status();meta=info.json()
    revision=meta['sha'];files={f['rfilename'] for f in meta['siblings']}
    wanted=['config.json','vocab.txt','tokenizer_config.json','tokenizer.json','special_tokens_map.json','model.safetensors']
    hashes={}
    for name in wanted:
        if name not in files:continue
        target=a.output/name
        if not target.exists():
            response=requests.get(f'https://huggingface.co/bert-base-chinese/resolve/{revision}/{name}',stream=True,timeout=120);response.raise_for_status()
            partial=target.with_suffix(target.suffix+'.part')
            with partial.open('wb') as handle:
                for chunk in response.iter_content(1024*1024):handle.write(chunk)
            os.replace(partial,target)
        with target.open('rb') as handle:hashes[name]=hashlib.file_digest(handle,'sha256').hexdigest()
        print(json.dumps(dict(file=name,bytes=target.stat().st_size)),flush=True)
    if 'model.safetensors' not in hashes:raise RuntimeError('Require safetensors, no downloaded pickle execution')
    (a.output/'provenance.json').write_text(json.dumps(dict(model='bert-base-chinese',revision=revision,sha256=hashes),indent=2))
    print(json.dumps(dict(status='complete',revision=revision)))

if __name__=='__main__':main()
