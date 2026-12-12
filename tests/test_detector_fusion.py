import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from shapely.geometry import box

from aicup_solar.detector_fusion import (
    apply_gate,associate_boxes,geometry_digest,logo_scores,quota_selection,relative_features,ranking_ap,
)


def fixture():
    rows=[];raw={};blob={};det={}
    for name,modality,colour in [('colour','IR',True),('grey','IR',False),('eo','EO',False)]:
        inst=[dict(wkb=box(j*20,0,j*20+10,10).wkb_hex) for j in range(3)]
        rows.append(dict(sample_id=name,metadata=dict(modality=modality),instances=inst));raw[name]=dict(anomaly=[.001]*3)
        if modality=='IR':
            blob[name]=dict(colour=colour,z=[1.,2.,7.],small=[False,True,False],geometry_sha256=geometry_digest(inst))
            det[name]=dict(colour=colour,det=[.4,.99,.1],geometry_sha256=geometry_digest(inst))
    return dict(samples=json.dumps(dict(samples=rows)),raw=raw),det,blob


def test_gate_threshold_small_grey_eo_and_no_demotions():
    cache,det,blob=fixture();cache['raw']['colour']['anomaly'][2]=.999
    assert apply_gate(cache,det,blob,.4)==1
    assert cache['raw']['colour']['anomaly']==[.999,.001,.999]
    assert cache['raw']['grey']['anomaly']==[.001]*3
    assert cache['raw']['eo']['anomaly']==[.001]*3


def test_same_length_reordered_geometry_is_rejected():
    cache,det,blob=fixture();rows=json.loads(cache['samples']);rows['samples'][0]['instances'].reverse();cache['samples']=json.dumps(rows)
    with pytest.raises(ValueError,match='fingerprint'):apply_gate(cache,det,blob,.4)


def test_legacy_requires_exact_canonical_reference():
    cache,det,blob=fixture();reference=copy.deepcopy(cache)
    for value in det.values():del value['geometry_sha256']
    with pytest.raises(ValueError,match='canonical'):apply_gate(cache,det,blob,.4)
    assert apply_gate(cache,det,blob,.4,reference=reference)==1


def test_blob_source_order_is_checked_even_with_modern_detector():
    cache,det,blob=fixture();blob['colour']['geometry_sha256']='0'*64
    with pytest.raises(ValueError,match='blob geometry'):apply_gate(cache,det,blob,.4)


@pytest.mark.parametrize('damage',['length','colour','nan','small','eo'])
def test_malformed_sources_rejected_atomically(damage):
    cache,det,blob=fixture();before=copy.deepcopy(cache)
    if damage=='length':blob['grey']['small'].pop()
    elif damage=='colour':det['grey']['colour']=True
    elif damage=='nan':det['grey']['det'][0]=float('nan')
    elif damage=='small':blob['grey']['small'][0]='false'
    else:det['eo']=copy.deepcopy(det['grey'])
    with pytest.raises(ValueError):apply_gate(cache,det,blob,.4)
    assert cache==before


def test_inner90_centres_and_per_module_counts():
    p=[box(0,0,100,100),box(100,0,200,100)]
    b=[[40,40,60,60],[45,45,55,55],[0,0,4,4],[140,40,160,60]]
    maximum,count,matches=associate_boxes(p,b,[.4,.7,.99,.8])
    np.testing.assert_allclose(maximum,[.7,.8]);np.testing.assert_array_equal(count,[2,1]);assert matches==[[0,1],[3]]


def test_ultralytics_bgr_array_becomes_rgb_tensor_once():
    from ultralytics.engine.predictor import BasePredictor
    predictor=BasePredictor(overrides=dict(rect=False));predictor.device=torch.device('cpu');predictor.imgsz=(64,64)
    predictor.model=SimpleNamespace(fp16=False,pt=True,stride=32)
    bgr=np.zeros((64,64,3),np.uint8);bgr[:]=[7,19,233]
    value=predictor.preprocess([bgr])
    np.testing.assert_allclose(value[0,:,0,0],[233/255,19/255,7/255],rtol=1e-6)


def test_ultralytics_detection_boxes_return_original_640x512_coordinates():
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    predictor=DetectionPredictor();predictor.model=SimpleNamespace(names={0:'synthetic'})
    pred=torch.tensor([[100.,114.,200.,214.,.8,0.]])
    result=predictor.construct_result(pred,torch.zeros(1,3,640,640),np.zeros((512,640,3),np.uint8),'synthetic.jpg')
    np.testing.assert_allclose(result.boxes.xyxy,[[100,50,200,150]],atol=1e-5);assert result.orig_shape==(512,640)


def test_frame_ranks_do_not_depend_on_other_frames_or_monotone_intensity():
    x=np.array([[0,1],[2,1],[1,4],[0,0],[2,4]],float);frames=np.array([0,0,0,1,1])
    a=relative_features(x,frames);np.testing.assert_array_equal(a[:3],relative_features(np.exp(x[:3]),frames[:3]))
    x[3:]+=1000;np.testing.assert_array_equal(a[:3],relative_features(x,frames)[:3])


def test_quota_split_cost_and_ties():
    hit=quota_selection([.9,.8,.8,.7],[True]*4,3,cost=[2,2,1,1])
    np.testing.assert_array_equal(hit,[True,False,True,False])
    np.testing.assert_array_equal(quota_selection([1,1,1],[True]*3,1),[True,False,False])


def test_logo_held_labels_cannot_change_held_predictions():
    x=np.array([[0],[1],[.1],[.9],[.2],[.8]]);y=np.array([0,1,0,1,0,1]);g=np.array(['a','a','b','b','c','c'])
    first,_=logo_scores(x,y,g);y[:2]=1-y[:2];second,_=logo_scores(x,y,g)
    np.testing.assert_array_equal(first[:2],second[:2])


def test_tied_ap_is_prevalence_and_cannot_depend_on_annotation_order():
    assert ranking_ap([1,0,0,0],[0,0,0,0])==.25
    assert ranking_ap([0,0,0,1],[0,0,0,0])==.25
    assert ranking_ap([0,0],[1,2]) is None


def test_quota_hash_ties_are_invariant_to_row_permutation():
    score=np.ones(3);keys=np.array(['b','a','c']);permutation=np.array([2,0,1])
    original=quota_selection(score,[True]*3,1,tie_break=keys)
    changed=quota_selection(score[permutation],[True]*3,1,tie_break=keys[permutation])
    np.testing.assert_array_equal(keys[original],keys[permutation][changed])
