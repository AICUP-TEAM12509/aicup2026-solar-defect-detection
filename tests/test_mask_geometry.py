import os,time,json
from pathlib import Path
import numpy as np
import pytest
import cv2
import yaml
from aicup_solar.mask_geometry import affine,mosaic,retained_targets


def fixture(channels=4):
    mask=np.zeros((128,128),np.uint8);mask[20:60,25:65]=1;mask[30:45,35:50]=0
    mask[80:100,90:115]=1
    image=np.full((128,128,channels),20,np.uint8);image[mask!=0]=240
    return image,mask[None],np.array([0])


def aligned(image,masks):
    union=np.any(masks!=0,axis=0).astype(np.uint8)
    interior=cv2.erode(union,np.ones((3,3),np.uint8))!=0
    outside=cv2.dilate(union,np.ones((3,3),np.uint8))==0
    if interior.any():assert np.min(image[interior])>180
    if outside.any():assert np.max(image[outside])<=114
    assert all(np.array_equal(image[...,0],image[...,c]) for c in range(image.shape[2]))


@pytest.mark.parametrize('channels',[3,4])
def test_affine_mosaic_alignment_reproducibility_and_filter(channels):
    image,masks,classes=fixture(channels)
    a,am,matrix=affine(image,masks,scale=.25,translation=.2,degrees=25,rng=np.random.default_rng(5))
    b,bm,_=affine(image,masks,scale=.25,translation=.2,degrees=25,rng=np.random.default_rng(5))
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(am,bm);aligned(a,am)
    items=[fixture(channels) for _ in range(4)]
    a,am,ac=mosaic(items,128,[114]*channels,rng=np.random.default_rng(7))
    b,bm,bc=mosaic(items,128,[114]*channels,rng=np.random.default_rng(7))
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(am,bm);aligned(a,am)
    tiny=np.zeros((3,128,128),np.uint8);tiny[0,0,0]=1;tiny[1,5:15,8:18]=1
    kept,cls,boxes=retained_targets(tiny,np.array([0,1,2]),4,128)
    assert cls.tolist()==[1] and len(kept)==1
    np.testing.assert_allclose(boxes[0],[(8+18)/256,(5+15)/256,10/128,10/128])


def test_validation_ignores_random_augmentation_and_area_filter(tmp_path):
    from aicup_solar.synthetic import generate_samples
    from aicup_solar.segmentation import export_dataset
    from aicup_solar.split import Fold
    from aicup_solar.mask_dataset import NativeMaskDataset
    from ultralytics.cfg import get_cfg
    samples=generate_samples(4,seed=2)
    config=yaml.safe_load(Path('configs/seg_native.yaml').read_text())|dict(native_mask_min_area=999999)
    path=export_dataset(samples,Fold((0,1),(2,3)),config,tmp_path/'data')
    hyp=get_cfg(overrides=dict(mosaic=1.,translate=.3,scale=.4,degrees=30.,fliplr=.5,flipud=.5))
    dataset=NativeMaskDataset(img_path=str(path.parent/'images/val'),imgsz=128,data=yaml.safe_load(path.read_text()),
        task='segment',augment=False,hyp=hyp,rect=False)
    np.random.seed(7);a=dataset[0];state=np.random.get_state()
    b=dataset[0];now=np.random.get_state()
    assert state[2:]==now[2:] and np.array_equal(state[1],now[1])
    assert len(a['masks'])>0
    np.testing.assert_array_equal(a['masks'].numpy(),b['masks'].numpy())


@pytest.mark.slow
def test_actual_native_mosaic_affine_training():
    from aicup_solar.synthetic import generate_samples
    from aicup_solar.segmentation import train,predict
    from aicup_solar.split import grouped_folds
    root=Path(os.environ.get('AICUP_DATA_ROOT','D:/aicup-solar' if os.name=='nt' else '/mnt/d/aicup-solar'))
    config=yaml.safe_load(Path('configs/seg_native.yaml').read_text())
    config.update(output=str(root/'runs'/f'wp5-aug-{time.time_ns()}'),model=str(root/'yolo11n-seg.pt'),
        ledger=str(root/'runs/wp5-ledger.jsonl'),native_mask_min_area=4,native_fill=[114,114,114,0])
    config['training'].update(mosaic=1.,translate=.15,scale=.25,degrees=15.,fliplr=.5,flipud=.5)
    samples=generate_samples(12,seed=7);fold=grouped_folds(samples,3,seed=42)[0]
    report=train(samples,fold,config,Path.cwd())
    predictions=predict([samples[i] for i in fold.val_indices],config,report['weights'],Path.cwd())
    assert any(s.instances for s in predictions)
    Path(config['output'],'smoke.json').write_text(json.dumps(report));print(report)


def test_close_mosaic_actually_disables_native_mosaic(tmp_path,monkeypatch):
    """Ultralytics passes a COPY of the args to close_mosaic for the final epochs."""
    from copy import copy
    from aicup_solar.synthetic import generate_samples
    from aicup_solar.segmentation import export_dataset
    from aicup_solar.split import Fold
    from aicup_solar import mask_dataset
    from ultralytics.cfg import get_cfg
    samples=generate_samples(4,seed=2)
    config=yaml.safe_load(Path('configs/seg_native.yaml').read_text())
    path=export_dataset(samples,Fold((0,1),(2,3)),config,tmp_path/'data')
    hyp=get_cfg(overrides=dict(mosaic=1.,translate=0.,scale=0.,degrees=0.,fliplr=0.,flipud=0.,hsv_h=0.,hsv_s=0.,hsv_v=0.))
    dataset=mask_dataset.NativeMaskDataset(img_path=str(path.parent/'images/train'),imgsz=128,
        data=yaml.safe_load(path.read_text()),task='segment',augment=True,hyp=hyp,rect=False)
    calls=[]
    original=mask_dataset.mosaic
    monkeypatch.setattr(mask_dataset,'mosaic',lambda *a,**k:(calls.append(1),original(*a,**k))[1])
    dataset[0]
    assert calls==[1]
    dataset.close_mosaic(hyp=copy(hyp))
    for _ in range(5):dataset[0]
    assert calls==[1]
    assert hyp.mosaic==1.  # the caller's arguments are not mutated
