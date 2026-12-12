import numpy as np
from aicup_solar.relative_thermal import robust_heat,thermal_features,fuse_probability
from aicup_solar.thermal_palette import palette_image


def test_identical_single_and_empty_modules_do_not_invent_anomaly():
    score,z=robust_heat(np.ones((8,3)),[100]*8);assert not score.any()
    score,z=robust_heat(np.ones((1,3)),[100]);assert score[0]==0
    score,z=robust_heat(np.empty((0,3)),[]);assert len(score)==0


def test_hot_outlier_has_higher_label_free_score_and_no_zero_mad_explosion():
    x=np.array([[80,90,.0],[80,90,0],[80,90,0],[160,200,.2]])
    score,z=robust_heat(x,[1000]*4)
    assert score[-1]>score[:-1].max() and np.isfinite(z).all()


def test_nonmonotonic_palette_is_flagged_and_fusion_bypassed():
    gray=np.tile(np.arange(16,240,dtype=np.uint8),(128,1));image=palette_image(gray,'turbo')
    quads=[np.array([[0,0],[223,0],[223,127],[0,127]],float)]
    score,features,z,meta=thermal_features(image,quads)
    assert not meta['valid_monotonic']
    p=np.array([1e-12]);np.testing.assert_array_equal(fuse_probability(p,score,.5,False),p)
    np.testing.assert_array_equal(fuse_probability(p,score,0),p)


def test_rule_features_and_score_on_monotonic_palette_are_finite():
    image=np.full((96,160,3),70,np.uint8);image[:,80:]=180
    quads=[np.array([[0,0],[79,0],[79,95],[0,95]],float),np.array([[80,0],[159,0],[159,95],[80,95]],float)]
    for name in ['hot','inferno']:
        colored=palette_image(image[...,0],name)
        score,features,z,meta=thermal_features(colored,quads)
        assert meta['valid_monotonic'] and np.isfinite(features).all() and score[1]>score[0]


def test_fusion_weight_cannot_use_outer_source_labels_or_probabilities():
    from aicup_solar.relative_thermal import training_weight
    p=np.array([.9,.8,.1,.2,.5,.5]);heat=np.array([5,4,0,1,100,100],float);y=np.array([1,1,0,0,0,1]);train=np.arange(4)
    a=training_weight(p,heat,y,train)
    p[4:]=np.nan;heat[4:]=np.nan;y[4:]=1-y[4:]
    assert training_weight(p,heat,y,train)==a and a[0]==0


def test_single_module_has_no_peer_evidence_and_preserves_classifier():
    image=np.full((32,48,3),100,np.uint8);q=np.array([[0,0],[47,0],[47,31],[0,31]],float)
    score,features,z,meta=thermal_features(image,[q])
    assert meta['valid_monotonic'] and not meta['usable_relative']
    p=np.array([.9]);np.testing.assert_array_equal(fuse_probability(p,score,1,meta['usable_relative']),p)
