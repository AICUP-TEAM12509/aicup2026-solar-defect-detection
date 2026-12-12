"""Competition adapter. Raw images/labels/reasons/kit stay outside the repository."""
import csv,json
from pathlib import Path
from PIL import Image
from .schema import ImageSource,Sample,Instance,validate_sample

LABELS=('solar_panel','hotspot','crack')


def polygon(points):
    """Platform geometry policy, deliberately NOT make_valid or clipping."""
    from shapely.geometry import Polygon,box
    if len(points)==2:
        (x,y),(u,v)=points;shape=box(min(x,u),min(y,v),max(x,u),max(y,v))
    else:shape=Polygon(points)
    return shape if shape.is_valid else shape.buffer(0)


def image_source(path):
    with Image.open(path) as image:w,h=image.size
    return ImageSource('rgbfile:'+str(path.resolve()),(h,w,3),'|u1'),(h,w)


def test_keys(kit):
    with (Path(kit)/'test_images.csv').open(encoding='utf-8-sig',newline='') as handle:
        values=[r['filename'].strip() for r in csv.DictReader(handle)]
    if len(values)!=len(set(values)) or any(not p.startswith('test/') or '..' in Path(p).parts for p in values):
        raise ValueError('Invalid test image manifest')
    return values


def read_train(config):
    with (Path(config['supplement'])/'train_groups.csv').open(encoding='utf-8-sig',newline='') as handle:
        rows=list(csv.DictReader(handle))
    groups={r['frame_id']:r['group'] for r in rows}
    if len(groups)!=len(rows):raise ValueError('Duplicate frame group entries')
    samples=[]
    for modality in ('EO','IR'):
        labels=Path(config['train_base'])/'train'/modality/'label'
        for path in sorted(labels.glob('*.json')):
            raw=json.loads(path.read_text(encoding='utf-8-sig'))
            frame=path.stem
            if frame not in groups:raise ValueError('Training frame missing group')
            image=labels.parent/'image'/(frame+'.jpg');source,size=image_source(image)
            if size!=(raw['imageHeight'],raw['imageWidth']):raise ValueError('Label/image dimensions mismatch')
            instances=[]
            for index,obj in enumerate(raw['shapes']):
                if obj['label'] not in LABELS or obj['shape_type']!='polygon':raise ValueError('Unsupported official annotation')
                shape=polygon(obj['points'])
                if shape.is_empty:raise ValueError(f'Zero-area training annotation: {modality} index {index}')
                instances.append(Instance(shape,obj['label'],obj.get('reason')))
            key=f'train/{modality}/image/{frame}.jpg'
            samples.append(validate_sample(Sample(key,{'image':source},size,instances,groups[frame],False,
                dict(frame_id=frame,modality=modality,label_path=str(path.resolve()))),repair=False))
    if {s.metadata['frame_id'] for s in samples}!=set(groups):raise ValueError('Group/frame coverage differs')
    return samples


def read_test(config):
    samples=[]
    for key in test_keys(config['kit']):
        parts=Path(key).parts
        if len(parts)!=4 or parts[1] not in ('EO','IR') or parts[2]!='image':raise ValueError('Unexpected test path')
        source,size=image_source(Path(config['test_base'])/key)
        samples.append(Sample(key,{'image':source},size,[],None,False,dict(frame_id=Path(key).stem,modality=parts[1])))
    return samples
