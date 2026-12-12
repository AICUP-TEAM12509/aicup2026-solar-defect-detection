import numpy as np
import pytest
from aicup_solar.anomaly_augment import peer_medians,transplant,relative_view,strong_appearance


@pytest.mark.parametrize('n',[2,3,4,5,8])
def test_peer_median_matches_independent_leave_one_out_sort(n):
    x=np.random.default_rng(n).integers(0,8,(n,6,8,3),dtype=np.uint8)
    expected=np.stack([np.rint(np.median(np.delete(x,i,axis=0),axis=0)).astype(np.uint8) for i in range(n)])
    np.testing.assert_array_equal(peer_medians(x),expected)


def test_transplant_keeps_interior_label_pixels_and_recipient_context():
    interior=np.full((96,160,3),200,np.uint8);background=np.full_like(interior,40)
    x=transplant(interior,background)
    assert (x[48,80]==200).all() and (x[0,0]==40).all()
    assert ((x>40)&(x<200)).any()


def test_transplant_feather_starts_inside_exact_warp_destination():
    from aicup_solar.anomaly_augment import interior_alpha
    alpha=interior_alpha((6,6,3),margin=.25)
    # warp's module corners are (1,1)..(4,4), not 5/6..25/6.
    assert not alpha[:2].any() and not alpha[-2:].any()
    assert not alpha[:,:2].any() and not alpha[:,-2:].any()
    assert alpha[2:4,2:4].min()==1
    assert interior_alpha((6,6,3),margin=.25) is alpha
    assert not alpha.flags.writeable


def test_relative_input_has_no_peer_label_dependency_and_strong_seed_repeats():
    x=np.full((24,32,3),160,np.uint8);x[:4]=0
    assert not relative_view(x,x)[:4].any()
    assert (relative_view(x,x)[4:]==128).all()
    a=strong_appearance(x,np.random.default_rng(42),'IR');b=strong_appearance(x,np.random.default_rng(42),'IR')
    np.testing.assert_array_equal(a,b)
    assert not a[:4].any() and a.dtype==np.uint8


def test_transplant_dataset_never_uses_heldout_context(tmp_path,monkeypatch):
    import torch
    from aicup_solar.anomaly_dataset import AnomalyCrops
    from aicup_solar import module_cls as mc
    x=np.stack([np.full((96,160,3),v,np.uint8) for v in [200,40,255]])
    np.save(tmp_path/'x.npy',x);np.save(tmp_path/'rows.npy',[[0,0,1],[1,0,0],[2,0,1]])
    np.save(tmp_path/'groups.npy',['train-a','train-b','heldout'])
    monkeypatch.setattr(mc,'augment',lambda crop,*args:crop.transpose(2,0,1).astype(np.float32)/255)
    dataset=AnomalyCrops(tmp_path,[0,1],[1,0],40,42,'EO','swap')
    seen_blend=False
    torch.manual_seed(42)
    for k in range(40):
        crop,label=dataset[k]
        assert crop.max()<=200/255+1e-6
        assert float(crop[0,48,80])==pytest.approx((200 if label.item()==1 else 40)/255)
        seen_blend|=bool(((crop>40/255)&(crop<200/255)).any())
    assert seen_blend


def test_torchvision_efficientnet_head_supports_same_module_interface():
    import torch
    from aicup_solar.module_cls import ModuleNet
    previous=torch.get_num_threads();torch.set_num_threads(1)
    try:
        model=ModuleNet(classes=4,pretrained=False,arch='efficientnet_b0').eval()
        with torch.inference_mode():result=model(torch.zeros(2,3,32,64))
        assert result.shape==(2,4) and torch.isfinite(result).all()
    finally:torch.set_num_threads(previous)


def test_full_budget_dataset_matches_legacy_sampling_and_weak_augmentation(tmp_path):
    import torch
    from aicup_solar.anomaly_dataset import AnomalyCrops
    from aicup_solar.crop_bank import IndexedBank
    from test_wp8_audit import script
    cli=script('module_cls')
    x=np.random.default_rng(3).integers(0,255,(4,24,40,3),dtype=np.uint8);y=np.array([0,1,0,1])
    np.save(tmp_path/'x.npy',x);np.save(tmp_path/'rows.npy',np.array([[i,0,y[i]] for i in range(4)]));np.save(tmp_path/'groups.npy',['a','b','c','d'])
    old=cli.Crops(IndexedBank(tmp_path/'x.npy',range(4)),y,0.,10,42)
    new=AnomalyCrops(tmp_path,range(4),y,10,42,'EO',legacy_rng=True)
    torch.manual_seed(13);expected=[old[i] for i in range(10)]
    torch.manual_seed(13);actual=[new[i] for i in range(10)]
    for (a,ya),(b,yb) in zip(expected,actual):
        assert torch.equal(a,b) and torch.equal(ya,yb)
    new.legacy_rng=False
    torch.manual_seed(17);expected=new[0]
    del new.legacy_rng  # a pre-field parent state arriving in a newer worker
    torch.manual_seed(17);actual=new[0]
    assert torch.equal(expected[0],actual[0]) and torch.equal(expected[1],actual[1])
