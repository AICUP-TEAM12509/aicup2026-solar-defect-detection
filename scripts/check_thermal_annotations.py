"""Training-only sanity check of feature/annotation indices and crop previews."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import cv2,numpy as np
from aicup_solar.schema import samples_from_json
from aicup_solar import module_cls as mc,module_split as ms
from aicup_solar.relative_thermal import thermal_features


def main():
    if not sys.flags.isolated:raise SystemExit('Use python -I')
    root=Path('D:/aicup-solar/runs/wp10');out=root/'debug';out.mkdir(exist_ok=True)
    samples=samples_from_json(Path('D:/aicup-solar/runs/wp7/prepared/train.json').read_text(encoding='utf-8'))
    rows=np.load('D:/aicup-solar/runs/wp9/banks/IR/rows.npy');lookup={(int(i),int(j)):k for k,(i,j,_) in enumerate(rows)}
    with np.load(root/'thermal/gray-features.npz') as z:cached=z['features']
    tiles=[];maximum=0.
    for group in ['G01','G02','G03','G04']:
        index,sample=next((i,s) for i,s in enumerate(samples) if s.metadata['modality']=='IR' and s.group_id==group and any(x.label=='hotspot' for x in s.instances))
        rgb=ms.read_rgb(sample.images['image'].uri);quads=[mc.module_quad(x.polygon) for x in sample.instances]
        score,features,z,meta=thermal_features(rgb,quads)
        for j,value in enumerate(features):maximum=max(maximum,float(abs(cached[lookup[index,j]]-value).max()))
        chosen=[next(j for j,x in enumerate(sample.instances) if x.label=='hotspot')]+[j for j,x in enumerate(sample.instances) if x.label=='solar_panel'][:2]
        row=[]
        for j in chosen:
            crop=mc.warp(mc.classifier_view(rgb,'IR'),quads[j],size=(96,160),margin=0)
            tile=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2BGR),(320,192));cv2.putText(tile,group+' '+sample.instances[j].label,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),1);row.append(tile)
        while len(row)<3:row.append(np.zeros_like(row[0]))
        tiles.append(np.hstack(row))
    if maximum!=0:raise ValueError(f'Cached/annotation feature alignment differs: {maximum}')
    if not cv2.imwrite(str(out/'training-annotation-check.png'),np.vstack(tiles)):raise OSError('Preview write failed')
    result=dict(training_only=True,groups=4,feature_alignment_max_abs_error=maximum)
    (out/'annotation-check.json').write_text(json.dumps(result),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
