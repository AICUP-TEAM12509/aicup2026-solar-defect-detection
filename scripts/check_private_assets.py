"""Reject raw assets and exact private reason/kit copies in git-visible files."""
import argparse,json,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--data',type=Path,default=Path('D:/aicup-solar/data'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    files=subprocess.check_output(['git','ls-files','-z','--cached','--others','--exclude-standard'],cwd=a.repo).decode().split('\0')
    forbidden={'.jpg','.jpeg','.png','.tif','.tiff','.npy','.npz','.pt','.pth','.safetensors','.zip'}
    bad=[];blobs=[]
    for name in filter(None,files):
        path=a.repo/name
        if path.suffix.lower() in forbidden or path.name in {'make_submission.py','test_images.csv','train_groups.csv','sample_submission.json'}:bad.append(name)
        blob=path.read_bytes();blobs.append((name,blob))
        if path.suffix=='.json':
            value=json.loads(blob)
            if isinstance(value,dict) and ('shapes' in value or 'imageData' in value):bad.append(name)
            if isinstance(value,dict) and 'samples' in value and any(not s.get('synthetic',False) for s in value['samples']):bad.append(name)
    roots=list(a.data.glob('9_16_train_set/extracted/*/train/*/label')) if a.data.exists() else []
    reasons=set()
    for directory in roots:
        for path in directory.glob('*.json'):
            for obj in json.loads(path.read_text(encoding='utf-8-sig'))['shapes']:
                if isinstance(obj.get('reason'),str) and obj['reason']:reasons.add(obj['reason'].encode())
    for name,blob in blobs:
        if any(reason in blob for reason in reasons):bad.append(name)
    for path in a.data.glob('evaluation_kit/extracted/*/*') if a.data.exists() else []:
        if path.is_file() and any(blob==path.read_bytes() for _,blob in blobs):bad.append('exact author-kit copy')
    if bad:raise SystemExit('Confidential asset check failed: '+', '.join(sorted(set(bad))))
    print(json.dumps(dict(status='PASS',git_visible_files=len(blobs),private_reason_strings_checked=len(reasons),raw_assets_tracked=False)))

if __name__=='__main__':main()
