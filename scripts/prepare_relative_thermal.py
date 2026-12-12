"""CPU-only train features and programmatic false-colour validation crops."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import cv2,numpy as np
from aicup_solar import provenance,module_cls as mc,module_split as ms
from aicup_solar.schema import samples_from_json
from aicup_solar.relative_thermal import thermal_features
from aicup_solar.thermal_palette import palette_image


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp10/thermal'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.output.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Private output required')
    a.output.mkdir(parents=True,exist_ok=True);manifest=Path('D:/aicup-solar/runs/wp7/prepared/train.json');samples=samples_from_json(manifest.read_text(encoding='utf-8'))
    bank=Path('D:/aicup-solar/runs/wp9/banks/IR');rows=np.load(bank/'rows.npy');modes=['gray','hot','inferno','turbo']
    identity=dict(manifest_sha256=provenance.file_sha(manifest),rows_sha256=provenance.file_sha(bank/'rows.npy'),
                  implementation={n:provenance.file_sha(Path(__file__).resolve().parents[1]/n) for n in ['src/aicup_solar/relative_thermal.py','src/aicup_solar/thermal_palette.py','src/aicup_solar/module_cls.py']})
    meta=a.output/'info.json'
    if meta.exists():
        saved=json.loads(meta.read_text())
        if saved['identity']!=identity:raise ValueError('Thermal feature identity changed; use new output')
        for name,digest in saved['files'].items():
            if provenance.file_sha(a.output/name)!=digest:raise ValueError('Thermal cache changed')
        print(json.dumps(dict(status='reused_complete',modules=len(rows))));return
    outputs={};crops={}
    for mode in modes:
        outputs[mode]=dict(score=np.zeros(len(rows)),features=np.zeros((len(rows),3)),z=np.zeros((len(rows),3)),valid=np.zeros(len(rows),bool),usable=np.zeros(len(rows),bool))
        if mode in ['hot','inferno']:crops[mode]=np.lib.format.open_memmap(a.output/f'{mode}-crops.tmp',mode='w+',dtype=np.uint8,shape=(len(rows),96,160,3))
    audit=[]
    for ordinal,index in enumerate(np.unique(rows[:,0])):
        sample=samples[int(index)];image=ms.read_rgb(sample.images['image'].uri);indices=np.flatnonzero(rows[:,0]==index)
        quads=[mc.module_quad(sample.instances[int(rows[k,1])].polygon) for k in indices]
        if any(q is None for q in quads):raise ValueError('Invalid training module geometry')
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY);foreground=image.max(2)>10
        for mode in modes:
            value=image if mode=='gray' else palette_image(gray,mode)
            if mode!='gray':value[~foreground]=0
            score,features,z,info=thermal_features(value,quads)
            for key,x in [('score',score),('features',features),('z',z)]:outputs[mode][key][indices]=x
            outputs[mode]['valid'][indices]=info['valid_monotonic']
            outputs[mode]['usable'][indices]=info['usable_relative']
            audit.append(dict(sample=int(index),group=sample.group_id,mode=mode,palette=info['palette'],valid=info['valid_monotonic'],modules=len(quads),rmse=info['rmse']))
            if mode in crops:
                view=mc.classifier_view(value,'IR')
                for k,q in zip(indices,quads):crops[mode][k]=mc.warp(view,q,size=(96,160))
        if ordinal%100==0:print(json.dumps(dict(stage='train_thermal_features',images=ordinal)),flush=True)
    files={}
    for mode,value in outputs.items():
        path=a.output/f'{mode}-features.npz';np.savez(path,**value);files[path.name]=provenance.file_sha(path)
    for mode in list(crops):
        array=crops.pop(mode);array.flush();del array
        path=a.output/f'{mode}-crops.npy';(a.output/f'{mode}-crops.tmp').replace(path);files[path.name]=provenance.file_sha(path)
    (a.output/'palette-audit.json').write_text(json.dumps(audit),encoding='utf-8');files['palette-audit.json']=provenance.file_sha(a.output/'palette-audit.json')
    result=dict(identity=identity,files=files,modules=len(rows),note='Only train images; hot/inferno/turbo are artificial validation transforms, not measured test proportions')
    meta.write_text(json.dumps(result,indent=1),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
