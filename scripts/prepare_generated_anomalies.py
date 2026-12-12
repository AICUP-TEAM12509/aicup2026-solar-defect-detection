"""Training manifest only: numeric calibration proxies and optional private previews."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import cv2,numpy as np
from aicup_solar.schema import samples_from_json
from aicup_solar import module_cls as mc,module_split as ms,provenance
from aicup_solar.generated_anomalies import describe,fit_parameters,inject_frame,IR_TYPES,EO_TYPES


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('D:/aicup-solar/runs/wp10'));p.add_argument('--preview',action='store_true');a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    repo=Path(__file__).resolve().parents[1]
    if a.output.resolve().is_relative_to(repo) or a.output.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Private outputs outside repo and original data required')
    path=Path('D:/aicup-solar/runs/wp7/prepared/train.json');sha=provenance.file_sha(path)
    samples=samples_from_json(path.read_text(encoding='utf-8'));a.output.mkdir(parents=True,exist_ok=True)
    stats=a.output/'generation-statistics.json'
    if stats.exists():
        saved=json.loads(stats.read_text());records=saved['records']
        if saved['manifest_sha256']!=sha:raise ValueError('Training manifest changed')
    else:
        records=[]
        for i,s in enumerate(samples):
            modality=s.metadata['modality'];size=(192,320) if modality=='EO' else (96,160)
            image=ms.read_rgb(s.images['image'].uri)
            for j,x in enumerate(s.instances):
                crop=mc.warp(image,mc.module_quad(x.polygon),size=size)
                records.append(dict(sample=i,instance=j,modality=modality,group=s.group_id,positive=x.label!='solar_panel',**describe(crop)))
            if i%100==0:print(json.dumps(dict(stage='training_statistics',images=i,modules=len(records))),flush=True)
        stats.write_text(json.dumps(dict(manifest_sha256=sha,records=records)),encoding='utf-8')
    summaries={}
    for modality in ['EO','IR']:
        own=[r for r in records if r['modality']==modality];groups=sorted({r['group'] for r in own})
        summaries[modality]=dict(modules=len(own),positives=sum(r['positive'] for r in own),groups=groups,parameters=fit_parameters(own,groups,modality),
            note='Whole-module brightness, bright-area and dark-line proxies, not pixel-level defect ground truth')
        if a.preview:
            out=a.output/'previews';out.mkdir(exist_ok=True)
            for group in groups:
                r=next(x for x in own if x['group']==group and not x['positive']);s=samples[r['sample']];instance=s.instances[r['instance']]
                image=ms.read_rgb(s.images['image'].uri);quad=mc.module_quad(instance.polygon);size=(192,320) if modality=='EO' else (96,160)
                kinds=EO_TYPES if modality=='EO' else IR_TYPES;tiles=[]
                for ordinal,kind in enumerate(('original',)+kinds):
                    crop=mc.warp(mc.classifier_view(image,modality),quad,size=size) if kind=='original' else inject_frame(image,quad,modality,np.random.default_rng([42,ordinal]),summaries[modality]['parameters'],size,kind)[0]
                    tile=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2BGR),(240,144));cv2.putText(tile,kind,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1);tiles.append(tile)
                while len(tiles)%4:tiles.append(np.zeros_like(tiles[0]))
                mosaic=np.vstack([np.hstack(tiles[k:k+4]) for k in range(0,len(tiles),4)])
                if not cv2.imwrite(str(out/f'{modality}-{group}.png'),mosaic):raise OSError('Preview write failed')
    (a.output/'generation-summary.json').write_text(json.dumps(summaries,indent=1),encoding='utf-8');print(json.dumps(summaries))


if __name__=='__main__':main()
