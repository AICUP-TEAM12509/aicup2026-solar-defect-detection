from dataclasses import replace
import numpy as np
import pytest
from shapely.geometry import box
from aicup_solar.schema import Sample,Instance
from aicup_solar.location_thresholds import location_curve
from aicup_solar.official_scoring import evaluate


@pytest.mark.parametrize('seed',[1,2,3])
def test_prefix_curve_equals_official_for_duplicates_overlap_ties_and_missing_image_class(seed):
    rng=np.random.default_rng(seed);image=np.zeros((20,30,3),np.uint8)
    gt=[Sample('a',{'image':image},(20,30),[Instance(box(0,0,8,8),'crack'),Instance(box(9,0,17,8),'solar_panel')]),
        Sample('b',{'image':image},(20,30),[Instance(box(1,1,6,6),'solar_panel')])]
    # First two predictions have equal intersection but different area/IoU.
    # Sweeping high probability first must eventually restore original-order ties.
    polygons=[box(0,0,9,8),box(0,0,8,8),box(0,0,17,8),box(9,0,17,8),box(22,12,26,16)]
    p=np.array([.2,.9,.5,.5,.1])
    pred=[replace(gt[0],instances=[Instance(x,confidence=float(v)) for x,v in zip(polygons,p)]),
          replace(gt[1],instances=[Instance(box(1,1,6,6),confidence=.5),Instance(box(2,2,7,7),confidence=.2)])]
    thresholds=np.unique(np.r_[0,p,1,rng.uniform(0,1,8)])
    result=location_curve(gt,pred,'crack',thresholds)
    for k,t in enumerate(thresholds):
        selected=[replace(s,instances=[replace(x,label='crack' if x.confidence>=t else 'solar_panel') for x in s.instances]) for s in pred]
        expected=evaluate(gt,selected)['per_class']
        for name,cls in [('anomaly','crack'),('normal','solar_panel')]:
            for metric in ['pred','recall','precision','f1']:
                np.testing.assert_allclose(result[name][metric][k],expected[cls][metric],rtol=1e-12,atol=1e-12)


def test_threshold_curve_requires_unique_complete_ids():
    with pytest.raises(ValueError,match='IDs'):location_curve([], [Sample('x',{},(1,1))],'crack',[.5])
