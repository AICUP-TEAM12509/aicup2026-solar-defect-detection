"""Read-only data audit and lazy internal manifests. Run with python -I."""
import argparse,collections,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import yaml
from PIL import Image
from aicup_solar.official_data import read_train,read_test
from aicup_solar.schema import samples_to_json,resolve_image


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=Path('configs/official_paths.yaml'));p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I; downloaded assets are untrusted')
    config=yaml.safe_load(a.config.read_text());out=Path(config['output'])/'prepared';out.mkdir(parents=True,exist_ok=a.resume)
    start=time.perf_counter();train=read_train(config);test=read_test(config)
    for name,samples in [('train',train),('test',test)]:
        (out/f'{name}.json').write_text(samples_to_json(samples),encoding='utf-8')
    import cv2
    stats=dict(counts={},groups={},mask_iou={},color={},point_counts={},reason_stats={},instances_per_image={},dimensions={},seconds=0)
    for modality in ('EO','IR'):
        samples=[s for s in train if s.metadata['modality']==modality]
        counts=collections.Counter(i.label for s in samples for i in s.instances)
        stats['counts'][modality]=dict(images=len(samples),objects=dict(counts),anomaly_images=sum(any(i.label!='solar_panel' for i in s.instances) for s in samples))
        stats['dimensions'][modality]=sorted({s.size for s in samples})
        stats['instances_per_image'][modality]=dict(zip(['min','median','max'],map(float,np.quantile([len(s.instances) for s in samples],[0,.5,1]))))
        reasons={i.text for s in samples for i in s.instances if i.label!='solar_panel'}
        stats['reason_stats'][modality]=dict(unique=len(reasons),length_min=min(map(len,reasons)),length_max=max(map(len,reasons)))
        original={s.sample_id:json.loads(Path(s.metadata['label_path']).read_text(encoding='utf-8-sig'))['shapes'] for s in samples}
        stats['point_counts'][modality]=dict(collections.Counter(len(i['points']) for s in samples for i in original[s.sample_id]))
        for group in sorted({s.group_id for s in samples}):
            selected=[s for s in samples if s.group_id==group]
            stats['groups'].setdefault(group,{})[modality]=dict(images=len(selected),objects=dict(collections.Counter(i.label for s in selected for i in s.instances)))
        values={threshold:[] for threshold in [0,2,5,10,20]}
        colorful_train=0
        for s in samples:
            image=resolve_image(s,'image');gt=np.zeros(s.size,np.uint8)
            for i in original[s.sample_id]:cv2.fillPoly(gt,[np.asarray(i['points'],np.int32)],1)
            maximum=np.maximum(np.maximum(image[...,0],image[...,1]),image[...,2])
            minimum=np.minimum(np.minimum(image[...,0],image[...,1]),image[...,2]);foreground=maximum>10
            colorful_train+=bool(foreground.any() and ((maximum-minimum>10)&foreground).sum()/foreground.sum()>.1)
            inside=np.bincount(maximum[gt!=0],minlength=256);outside=np.bincount(maximum[gt==0],minlength=256)
            tp=inside[::-1].cumsum()[::-1];fp=outside[::-1].cumsum()[::-1];area=int((gt!=0).sum())
            for threshold in values:
                union=area+fp[threshold+1]
                values[threshold].append(float(tp[threshold+1]/union) if union else 0)
        stats['mask_iou'][modality]={t:dict(mean=float(np.mean(v)),min=float(min(v)),p05=float(np.quantile(v,.05))) for t,v in values.items()}
        stats['color']['train_'+modality]=dict(images=len(samples),colorful_images=colorful_train,rule='channel range >10 on >10% foreground')
        for split,collection in [('test',[s for s in test if s.metadata['modality']==modality])]:
            colorful=0
            for s in collection:
                image=resolve_image(s,'image');maximum=np.maximum(np.maximum(image[...,0],image[...,1]),image[...,2]);minimum=np.minimum(np.minimum(image[...,0],image[...,1]),image[...,2]);fg=maximum>10
                colorful+=bool(fg.any() and ((maximum-minimum>10)&fg).sum()/fg.sum()>.1)
            stats['color'][split+'_'+modality]=dict(images=len(collection),colorful_images=colorful,rule='channel range >10 on >10% foreground')
        stats.setdefault('repaired_multipart',{})[modality]=sum(i.polygon.geom_type=='MultiPolygon' for s in samples for i in s.instances)
        (out/'statistics-partial.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    stats['counts']['test']=dict(images=len(test),modalities=dict(collections.Counter(s.metadata['modality'] for s in test)))
    stats['seconds']=time.perf_counter()-start
    (out/'statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2)) # aggregate statistics ONLY, never reasons or raw labels

if __name__=='__main__':main()
