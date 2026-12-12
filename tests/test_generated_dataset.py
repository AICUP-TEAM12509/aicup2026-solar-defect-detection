import numpy as np
import torch
from aicup_solar.generated_dataset import GeneratedCrops
from aicup_solar import module_cls as mc


def test_zero_ratio_matches_existing_sampler_and_augmentation(tmp_path):
    import importlib.util
    from pathlib import Path
    import sys
    folder=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(folder))
    try:
        from module_cls import Crops
    finally:sys.path.pop(0)
    x=np.random.default_rng(42).integers(0,256,(6,24,40,3),dtype=np.uint8);y=np.array([0,1,0,0,1,0]);np.save(tmp_path/'x.npy',x)
    a=GeneratedCrops(tmp_path/'x.npy',np.arange(6),y,None,12,42,0);b=Crops(x,y,0,12,42)
    torch.manual_seed(51);left=[a[k] for k in range(12)]
    torch.manual_seed(51);right=[b[k] for k in range(12)]
    for (x,y),(u,v) in zip(left,right):torch.testing.assert_close(x,u,rtol=0,atol=0);assert y==v


def test_synthetic_only_never_reads_real_abnormal_pixels(tmp_path,monkeypatch):
    real=np.stack([np.full((24,40,3),80,np.uint8),np.full((24,40,3),255,np.uint8)]);np.save(tmp_path/'real.npy',real)
    generated=tmp_path/'generated';generated.mkdir();np.save(generated/'x.npy',np.stack([np.full((24,40,3),180,np.uint8),np.full((24,40,3),40,np.uint8)]));np.save(generated/'y.npy',[1,0])
    monkeypatch.setattr(mc,'augment',lambda crop,*args:crop.transpose(2,0,1).astype(np.float32))
    ds=GeneratedCrops(tmp_path/'real.npy',[0],[0],generated,100,42,1,True)
    torch.manual_seed(4);positive=0
    for i in range(100):
        x,y=ds[i];assert x.max()<255
        if y:assert x.min()==180;positive+=1
        else:assert x.min() in [40,80]
    assert positive>10
