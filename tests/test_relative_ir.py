import numpy as np
import torch
from shapely.geometry import box
from aicup_solar import relative_ir as ri,ir_blob,module_cls
from aicup_solar.schema import Sample,Instance


def scene():
    image=np.zeros((80,220,3),np.uint8);polys=[box(4+i*27,10,26+i*27,65) for i in range(8)]
    for p in polys:
        x,y,x2,y2=map(int,p.bounds);image[y:y2+1,x:x2+1]=80
    image[25:35,15:20]=230
    return image,polys


def test_channels_finite_small_and_black_and_reproduce_z():
    image,polys=scene()
    for n in [1,3,8]:
        maps,z=ri.canonical_maps(image,polys[:n]);assert maps.shape==(n,32,48,2)
        assert np.isfinite(maps).all() and abs(maps).max()<=4
        np.testing.assert_allclose(z,ir_blob.module_scores(image,polys[:n])['z'],rtol=1e-6,atol=1e-6)
    maps,z=ri.canonical_maps(np.zeros_like(image),polys)
    assert not maps.any() and not z.any()
    maps,z=ri.canonical_maps(image,[]);assert maps.shape==(0,32,48,2)


def test_recolour_recomputes_physical_fields_and_is_deterministic():
    image,polys=scene();before=image.copy()
    transformed=ri.recolour(image,'JET',70)
    np.testing.assert_array_equal(transformed,ri.recolour(image,'JET',70))
    maps,_=ri.canonical_maps(transformed,polys);original,_=ri.canonical_maps(image,polys)
    assert not np.allclose(maps,original)
    np.testing.assert_array_equal(image,before)
    for mode in ri.PALETTES:assert ri.recolour(image,mode,95).shape==image.shape


def test_relative_fields_align_with_inner_crop_rectangle_and_context_zero():
    maps=np.ones((32,48,2),np.float32);value=ri.embed_maps(maps)
    assert not value[:10].any() and not value[:,:20].any()
    np.testing.assert_allclose(value[48,80],1)
    assert value.shape==(96,160,2)


def test_extra_weights_zero_and_initial_logits_equal_rgb_network():
    torch.set_num_threads(2);torch.manual_seed(5)
    original=module_cls.ModuleNet(pretrained=False).eval()
    torch.manual_seed(5);extended=ri.RelativeIRNet(pretrained=False).eval()
    assert not extended.body.conv1.weight[:,3:].count_nonzero()
    x=torch.rand(2,3,48,80);extra=torch.rand(2,2,48,80)*4
    with torch.no_grad():
        np.testing.assert_allclose(original(x).numpy(),extended(torch.cat([x,extra],1)).numpy(),rtol=2e-5,atol=2e-5)


def test_shared_geometry_preserves_channel_alignment_and_seed():
    crop=np.zeros((96,160,3),np.uint8);crop[30:65,50:110]=255
    # Use marker maps embedded exactly like crop's central bright rectangle.
    maps=np.ones((32,48,2),np.float32)
    a=ri.augment_input(crop,maps,np.random.default_rng(7))
    b=ri.augment_input(crop,maps,np.random.default_rng(7))
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(a[3],a[4]);assert np.isfinite(a).all()


def test_soft_cache_matches_official_with_duplicates_and_partial_overlap():
    from types import SimpleNamespace
    from aicup_solar.official_scoring import evaluate
    gt=[Instance(box(0,0,10,10),'hotspot'),Instance(box(10,0,20,10),'hotspot')]
    polygons=[box(0,0,10,10),box(0,0,9,10),box(3,0,18,10),box(40,0,45,10)]
    truth={'x':SimpleNamespace(instances=gt)};cache=ri.SoftHotspot(truth,{'x':polygons},[('x',0,4)])
    for code in range(16):
        hit=np.array([bool(code&(1<<i)) for i in range(4)])
        expected=evaluate({'x':gt},{'x':[Instance(p,'hotspot') for p,h in zip(polygons,hit) if h]})['per_class']['hotspot']
        for k,v in cache.score(hit).items():assert abs(v-expected[k])<1e-10


def test_threshold_selection_ignores_every_outer_prediction():
    from types import SimpleNamespace
    truth={sid:SimpleNamespace(instances=[Instance(box(0,0,10,10),'hotspot')]) for sid in ['train','outer']}
    polys={sid:[box(0,0,10,10)] for sid in truth}
    cache=ri.SoftHotspot(truth,polys,[('train',0,1),('outer',1,2)])
    kwargs=dict(calibrator=cache,z={'gray':np.zeros(2)},ids={'train'},thresholds=[.1,.5,.9])
    a=ri.select_threshold(probabilities={'gray':np.array([.6,.99])},**kwargs)
    b=ri.select_threshold(probabilities={'gray':np.array([.6,.01])},**kwargs)
    assert a==b and a[0]==.5
