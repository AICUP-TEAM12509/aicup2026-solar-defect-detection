import numpy as np
from shapely.geometry import box
from shapely.affinity import scale,translate
from aicup_solar.cross_modal import layout_matches,noisy_or_prior


def test_layout_matching_uses_relative_array_positions_not_pixel_coordinates():
    eo=[box(x*20,y*10,x*20+15,y*10+8) for y in range(3) for x in range(4)]
    ir=[translate(scale(p,xfact=.3,yfact=.7,origin=(0,0)),xoff=12,yoff=45) for p in eo]
    matches=layout_matches(eo,ir,.001)
    assert [(a,b) for a,b,d in matches]==[(i,i) for i in range(12)]
    assert not layout_matches(eo,[],.1)


def test_positive_prior_does_not_suppress_target_and_alpha_zero_is_identity():
    target=np.array([.1,.8]);prior=np.array([.5,.3])
    np.testing.assert_allclose(noisy_or_prior(target,prior,0),target)
    assert (noisy_or_prior(target,prior,.5)>=target).all()


def test_noisy_or_does_not_cancel_tiny_float32_probabilities():
    target=np.array([1e-12,1e-7,.1,.999],np.float32);prior=np.ones_like(target)
    np.testing.assert_array_equal(noisy_or_prior(target,prior,0),target.astype(np.float64))
