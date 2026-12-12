import numpy as np
import pytest
from aicup_solar.generated_anomalies import render,fit_parameters,IR_TYPES,EO_TYPES,inject_frame

PARAM=dict(area=[.05,.2],delta=[3,8],contrast=[30,80])


@pytest.mark.parametrize('modality,kinds',[('IR',IR_TYPES),('EO',EO_TYPES)])
def test_all_kinds_repeat_and_preserve_context_and_input(modality,kinds):
    image=np.full((96,160,3),80,np.uint8);before=image.copy()
    for kind in kinds:
        a,mask,meta=render(image,modality,np.random.default_rng(42),PARAM,kind)
        b,_,_=render(image,modality,np.random.default_rng(42),PARAM,kind)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(image,before)
        assert mask.max()>0 and np.array_equal(a[:10],image[:10])
        assert meta['positive']==(kind!='junction' if modality=='IR' else kind in EO_TYPES[:3])


def test_calibration_cannot_read_heldout_or_real_positive_in_synthetic_only_mode():
    rows=[dict(group=g,positive=p,delta=d,area=.1,contrast=40) for g,p,d in [('train',False,1),('train',True,5),('held',True,14)]]
    p=fit_parameters(rows,['train'],'IR');assert p['delta']==[5.,5.]
    p=fit_parameters(rows,['train'],'IR',True);assert p['delta']==[1.,1.] and p['calibration_count']==1


def test_frame_injection_keeps_source_immutable_and_returns_ranked_crop():
    image=np.full((80,120,3),70,np.uint8);before=image.copy();q=np.array([[10,10],[110,10],[110,70],[10,70]],np.float32)
    result,meta=inject_frame(image,q,'IR',np.random.default_rng(3),PARAM,(48,80),'cell')
    np.testing.assert_array_equal(image,before)
    assert result.shape==(48,80,3) and result.max()>result.min() and meta['positive']


def test_string_randomizes_orientation_and_band_position():
    crop=np.full((96,160,3),80,np.uint8);orientations=set();centers=set()
    for seed in range(30):
        _,mask,_=render(crop,'IR',np.random.default_rng(seed),PARAM,'string')
        yy,xx=np.where(mask>.5);orientations.add(bool(np.ptp(xx)>np.ptp(yy)));centers.add((round(xx.mean()/10),round(yy.mean()/10)))
    assert len(orientations)==2 and len(centers)>=4


def test_fragment_is_a_local_irregular_patch_not_a_radial_alias():
    crop=np.full((96,160,3),80,np.uint8)
    _,a,_=render(crop,'EO',np.random.default_rng(42),PARAM,'fragment')
    _,b,_=render(crop,'EO',np.random.default_rng(42),PARAM,'radial')
    assert not np.array_equal(a,b)
    assert (a>.1).sum()<(b>.1).sum()
