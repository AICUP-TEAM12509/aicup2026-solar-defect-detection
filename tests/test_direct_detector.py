import numpy as np
from types import SimpleNamespace
from shapely.geometry import box,Polygon
from aicup_solar.schema import Instance
from aicup_solar.direct_detector import minimum_obb,normalized_corners,ious,average_precision,overlap,merge_sample


def test_minimum_rectangle_contains_perspective_quad_and_reports_real_loss():
    p=Polygon([(0,0),(20,2),(16,10),(1,10)]);points,score=minimum_obb(p)
    rectangle=Polygon(points)
    assert points.shape==(4,2) and 0<score<1
    assert p.difference(rectangle).area<1e-9


def test_padded_normalization_roundtrip_keeps_outside_image_obb_corners():
    import pytest
    points=np.array([[-4,6],[18,-3],[24,16],[2,25]],float);size=(30,20);pad=8
    values=normalized_corners(points,size,pad)
    np.testing.assert_allclose(values*[size[1]+2*pad,size[0]+2*pad]-pad,points)
    with pytest.raises(ValueError):normalized_corners(points,size,0)


def test_ap_and_overlap_penalize_duplicate_boxes_and_count_misses():
    gt={'x':[Instance(box(0,0,10,10),'hotspot'),Instance(box(20,0,30,10),'hotspot')]}
    pred={'x':[Instance(box(0,0,10,10),'hotspot',confidence=.9),Instance(box(0,0,10,10),'hotspot',confidence=.8)]}
    assert .50<average_precision(gt,pred)<.51
    out=overlap(pred,gt);assert out['both']==1 and out['detector_only']==1 and out['baseline_only']==1


def test_candidate_a_preserves_other_classes_and_raw_detector_geometry():
    normal=Instance(box(0,0,10,10),'solar_panel');old=Instance(box(20,0,30,10),'hotspot',text='synthetic')
    base=SimpleNamespace(instances=[normal,old])
    # dataclasses.replace requires our actual sample contract.
    from aicup_solar.schema import Sample
    base=Sample('synthetic',{},(50,50),[normal,old],synthetic=True)
    new=Instance(box(1,1,11,11),'hotspot',confidence=.7)
    result=merge_sample(base,[new],'hotspot','A',lambda p:'synthetic')
    assert result.instances[0] is normal and result.instances[1].polygon.equals(new.polygon)
    assert base.instances==[normal,old]


def test_union_promotes_module_once_and_retains_unmatched_raw_box():
    from aicup_solar.schema import Sample
    base=Sample('synthetic',{},(100,100),[Instance(box(0,0,10,10),'solar_panel'),Instance(box(20,0,30,10),'hotspot',text='synthetic')],synthetic=True)
    detections=[Instance(box(0,0,10,10),'hotspot',confidence=.9),Instance(box(1,0,11,10),'hotspot',confidence=.8),Instance(box(50,50,60,60),'hotspot',confidence=.7)]
    result=merge_sample(base,detections,'hotspot','B',lambda p:'synthetic')
    assert len(result.instances)==3 and all(i.label=='hotspot' for i in result.instances)
    assert result.instances[0].polygon.equals(base.instances[0].polygon)
    assert result.instances[2].polygon.equals(detections[-1].polygon)
