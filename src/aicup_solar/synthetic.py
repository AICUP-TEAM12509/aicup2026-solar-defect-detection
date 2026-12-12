"""Fake paired RGB/uint16 IR geometry for wiring tests, never model quality."""
import numpy as np
from shapely.geometry import Point, box
from shapely.ops import unary_union

from .geometry import polygons_to_mask
from .schema import Instance, Sample, validate_sample

FAKE_DESCRIPTIONS = {
    "synthetic_spot": "Synthetic bright spot, generated for a wiring test.",
    "synthetic_ring": "Synthetic ring with an empty center, generated for a wiring test.",
    "synthetic_pair": "Synthetic disconnected pair, generated for a wiring test.",
}


def generate_samples(count=12, *, size=(128, 128), seed=0,instances_per_image=None,class_probabilities=None):
    if count < 0 or min(size) < 32:
        raise ValueError("count must be nonnegative and image sides at least 32")
    rng = np.random.default_rng(seed)
    if instances_per_image is not None and (not isinstance(instances_per_image,int) or not 0<=instances_per_image<=100):
        raise ValueError('instances_per_image must be an integer in [0,100]')
    if class_probabilities is not None:
        class_probabilities=np.asarray(class_probabilities,float)
        if class_probabilities.shape!=(3,) or not np.isfinite(class_probabilities).all() or (class_probabilities<0).any() or not np.isclose(class_probabilities.sum(),1):
            raise ValueError('Require three nonnegative class probabilities summing to one')
    h, w = size
    samples = []
    for index in range(count):
        rgb = rng.integers(10, 35, (h, w, 3), dtype=np.uint8)
        ir = rng.integers(800, 1200, (h, w), dtype=np.uint16)
        instances = []
        n=int(rng.integers(1, 4)) if instances_per_image is None else instances_per_image
        grid=3 if instances_per_image is None else max(1,int(np.ceil(np.sqrt(n))))
        for cell in rng.choice(grid*grid,size=n,replace=False):
            x,y=(cell%grid+.5)*w/grid,(cell//grid+.5)*h/grid
            radius=min(h,w)*rng.uniform(.065,.10)*3/grid
            label=list(FAKE_DESCRIPTIONS)[int(rng.integers(3) if class_probabilities is None else rng.choice(3,p=class_probabilities))]
            if label == "synthetic_spot":
                geometry = box(x-radius, y-radius, x+radius, y+radius)
            elif label == "synthetic_ring":
                geometry = Point(x, y).buffer(radius, quad_segs=12).difference(Point(x, y).buffer(radius*.4, quad_segs=8))
            else:
                geometry = unary_union([box(x-radius, y-radius/2, x-radius/4, y+radius/2),
                                        box(x+radius/4, y-radius/2, x+radius, y+radius/2)])
            mask = polygons_to_mask(geometry, size)
            rgb[mask] = rng.integers(100, 245, 3, dtype=np.uint8)
            ir[mask] = rng.integers(30000, 60000, dtype=np.uint16)
            instances.append(Instance(geometry, label, FAKE_DESCRIPTIONS[label]))
        samples.append(validate_sample(Sample(f"synthetic-{index:04}", {"rgb": rgb, "ir": ir}, size,
                          instances, group_id=f"synthetic-group-{index//2:03}", synthetic=True,
                          metadata={"purpose": "synthetic wiring only", "seed": seed})))
    return samples


def generate_lazy_dataset(root,*,count=300,size=(768,1024),ir_size=(384,512),instances_per_image=10,
                          class_probabilities=(.8,.15,.05),seed=42):
    """Synthetic-only known resize alignment, NOT a registration algorithm.
    Stores one image pair at a time. npy: URIs are our explicit local convention.
    """
    import cv2,json
    from pathlib import Path
    from dataclasses import replace
    from .schema import ImageSource,samples_to_json
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False)
    if min(ir_size)<1:raise ValueError('Invalid raw IR shape')
    samples=[]
    for i in range(count):
        sample=generate_samples(1,size=size,seed=seed+i,instances_per_image=instances_per_image,class_probabilities=class_probabilities)[0]
        rgb=sample.images['rgb'];raw=cv2.resize(sample.images['ir'],(ir_size[1],ir_size[0]),interpolation=cv2.INTER_NEAREST)
        aligned=cv2.resize(raw,(size[1],size[0]),interpolation=cv2.INTER_NEAREST)
        images={}
        for name,array in [('rgb',rgb),('ir_raw',raw),('ir',aligned)]:
            path=root/f'{i:06d}-{name}.npy';np.save(path,array,allow_pickle=False)
            if name!='ir_raw':images[name]=ImageSource('npy:'+str(path),array.shape,array.dtype.str)
        samples.append(replace(sample,sample_id=f'synthetic-{i:06d}',group_id=f'synthetic-group-{i//2:06d}',images=images,
            metadata=sample.metadata|dict(raw_ir_path=str(root/f'{i:06d}-ir_raw.npy'),alignment='synthetic known resize nearest; not real registration')))
    (root/'samples.json').write_text(samples_to_json(samples),encoding='utf-8')
    (root/'alignment.json').write_text(json.dumps(dict(synthetic=True,raw_rgb_size=size,raw_ir_size=ir_size,
        output_size=size,method='known synthetic resize; nearest; no real registration claim',seed=seed)),encoding='utf-8')
    return samples
