import json
from dataclasses import replace
import numpy as np
from shapely.geometry import box
from aicup_solar.seg_ensemble import ProbabilityInstance,compact,fuse_views,undo_flip,instantiate,save_cache,load_cache
from aicup_solar.schema import Sample


def test_horizontal_flip_has_independent_asymmetric_oracle():
    p=np.arange(6,dtype=np.float32).reshape(2,3)/10
    item=ProbabilityInstance(p,.8,'x',(1,2,4,4),(1,2),(7,11))
    result=undo_flip(item,'h')
    np.testing.assert_array_equal(result.probability,np.array([[.2,.1,0],[.5,.4,.3]],np.float32))
    assert result.origin==(7,2) and result.bbox==(7,2,10,4)


def test_roi_fusion_flip_cache_and_geometry_matches_dense(tmp_path):
    shape=(97,143)
    a=np.zeros(shape,np.float32);b=a.copy()
    rng=np.random.default_rng(4)
    a[13:45,19:70]=rng.random((32,51))
    b[17:49,23:74]=rng.random((32,51))
    one=ProbabilityInstance(a,.8,'fake',(19,13,70,45))
    two=ProbabilityInstance(b,.6,'fake',(23,17,74,49))
    ca,cb=compact(one),compact(two)
    assert ca.probability.nbytes<a.nbytes/4
    for view in ['h','v','hv']:
        np.testing.assert_array_equal(undo_flip(undo_flip(ca,view),view).dense(),a)
    merged=fuse_views([[ca],[cb],[]])[0]
    expected=(a+b)/3
    np.testing.assert_array_equal(merged.dense(),expected)
    assert merged.bbox==one.bbox # support extends beyond anchor; must not clip it
    sample=Sample('fake',{'rgb':np.zeros((*shape,3),np.uint8)},shape,[])
    x=instantiate([sample],[[merged]],conf=0,mask_threshold=.2)[0]
    y=instantiate([sample],[[replace(one,probability=expected)]],conf=0,mask_threshold=.2)[0]
    assert x.instances[0].polygon.equals(y.instances[0].polygon)
    path=tmp_path/'roi.npz';save_cache(path,[sample],[[merged]])
    restored=load_cache(path,[sample])[0][0]
    np.testing.assert_array_equal(restored.dense(),expected)
    assert restored.probability.shape!=shape
    empty=compact(replace(one,probability=np.zeros(shape,np.float32)))
    assert not instantiate([sample],[[empty]])[0].instances
    # Legacy v1 migration, including support outside anchor bbox.
    metadata=[dict(sample_id='fake',detections=[dict(confidence=.8,label='fake',bbox=one.bbox)])]
    np.savez_compressed(tmp_path/'old.npz',m0=expected[None],metadata=np.frombuffer(json.dumps(metadata).encode(),np.uint8))
    np.testing.assert_array_equal(load_cache(tmp_path/'old.npz',[sample])[0][0].dense(),expected)


def test_boundary_and_small_crop_estimate():
    d=ProbabilityInstance(np.ones((8,9),np.float32),.9,'fake',(0,0,7,6),(0,0),(3000,4000))
    r=undo_flip(d,'hv')
    assert r.origin==(3991,2992)
    assert 50*3000*4000*4==2_400_000_000
    assert 50*260*260*4==13_520_000
