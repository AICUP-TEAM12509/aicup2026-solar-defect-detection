import copy
import numpy as np
import pytest
from shapely.geometry import box
from aicup_solar.pvhsd import normalise_ir_frame,yolo_records,module_labels,modules_mask,winning_boundaries
from aicup_solar.detector_fusion import mean_score_records


def test_normalized_labels_follow_a_non_native_five_by_four_resize():
    image=np.zeros((1024,1280,3),np.uint8);image[480:545,600:680]=[255,20,10]
    resized=normalise_ir_frame(image);assert resized.shape==(512,640,3)
    original=yolo_records(['0 .5 .5 .2 .4'],1280,1024)[0]
    reduced=yolo_records(['0 .5 .5 .2 .4'],640,512)[0]
    np.testing.assert_allclose(np.array(original['box'])/2,reduced['box'])
    np.testing.assert_allclose(np.array(original['center'])/2,reduced['center'])
    assert resized[256,320,0]>200
    assert module_labels([box(250,150,390,360)],[reduced['center']]).tolist()==[True]


def test_native_image_is_unchanged_and_bad_aspect_is_rejected():
    native=np.arange(512*640*3,dtype=np.uint8).reshape(512,640,3)
    assert normalise_ir_frame(native) is native
    assert normalise_ir_frame(np.zeros((300,400,3),np.uint8)) is None


@pytest.mark.parametrize('row',['0 -.01 .5 .1 .1','0 nan .5 .1 .1','0 .5 .5 0 .1','1 .5 .5 .1 .1','0 .5 .5 .1'])
def test_invalid_yolo_labels_cannot_wrap_negative_mask_indices(row):
    with pytest.raises(ValueError):yolo_records([row],640,512)


def test_mask_union_and_inner90_label_are_deliberately_distinct():
    polys=[box(10,10,110,110)];mask=modules_mask((128,128),polys)
    assert mask[11,60]==1
    assert not module_labels(polys,[(60,11)])[0]
    assert module_labels(polys,[(60,60)])[0]
    assert not module_labels(polys,[(200,60)])[0]


def score_files():
    one={'s':dict(det=[.2,.8],count=[1,2],colour=True,n_boxes=3,geometry_sha256='a'*64)}
    two={'s':dict(det=[.6,.2],count=[2,1],colour=True,n_boxes=4,geometry_sha256='a'*64)}
    return one,two


def test_mean_is_elementwise_not_box_or_module_reordered():
    a,b=score_files();out=mean_score_records(a,b)['s']
    assert out['det']==[.4,.5] and out['count']==[2,2] and out['n_boxes']==4


@pytest.mark.parametrize('damage',['fingerprint','detlen','countlen','nan','range','count','colour'])
def test_mean_rejects_malformed_sources_before_zip_can_truncate(damage):
    a,b=score_files()
    if damage=='fingerprint':b['s']['geometry_sha256']='b'*64
    elif damage=='detlen':b['s']['det'].pop()
    elif damage=='countlen':b['s']['count'].pop()
    elif damage=='nan':b['s']['det'][0]=float('nan')
    elif damage=='range':b['s']['det'][0]=1.2
    elif damage=='count':b['s']['count'][0]=-1
    else:b['s']['colour']=False
    with pytest.raises(ValueError):mean_score_records(a,b)


def test_boundary_winner_uses_inner90_and_is_scale_invariant():
    polys=[box(0,0,100,100)];boxes=np.array([[0,49,0,51],[5,49,7,51],[49,49,51,51]],float);conf=np.array([1.,.8,.5])
    score,distance,relative=winning_boundaries(polys,boxes,conf)
    np.testing.assert_allclose(score,[.8]);np.testing.assert_allclose(distance,[6]);np.testing.assert_allclose(relative,[.06])
    _,larger,r=winning_boundaries([box(0,0,200,200)],boxes*2,conf)
    np.testing.assert_allclose(larger,distance*2);np.testing.assert_allclose(r,relative)
