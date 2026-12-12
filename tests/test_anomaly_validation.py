from dataclasses import replace
import numpy as np
import pytest
from shapely.geometry import box
from aicup_solar.schema import Sample,Instance
from aicup_solar.anomaly_validation import source_splits,ordered_split,binary_metrics


def samples():
    return [Sample(str(g)+'-'+str(i),{'image':np.zeros((8,12,3),np.uint8)},(8,12),
        [Instance(box(1,1,4,4),'crack' if g<2 else 'solar_panel')],group_id=str(g),synthetic=True,
        metadata=dict(modality='EO',frame_id=f'frame{i:03}')) for g in range(3) for i in range(10)]


def test_source_split_excludes_entire_source_but_keeps_all_other_groups():
    data=samples();splits=source_splits(data,'EO');assert len(splits)==2
    for group,tr,va in splits:
        assert len(tr)==20 and len(va)==10 and not set(tr)&set(va)
        assert all(data[i].group_id!=group for i in tr)


def test_cross_modal_prior_can_hold_out_a_normal_only_group_without_leakage():
    data=samples();[(group,tr,va)]=source_splits(data,'EO',['2'])
    assert group=='2' and len(tr)==20 and len(va)==10
    assert all(data[i].group_id!='2' for i in tr)
    with pytest.raises(ValueError,match='Unknown'):source_splits(data,'EO',['unknown'])


def test_temporal_order_is_never_guessed_from_anonymous_names():
    data=samples()
    with pytest.raises(ValueError,match='chronological'):ordered_split(data,'EO')
    tr,va=ordered_split(data,'EO',allow_anonymous_proxy=True)
    assert len(tr)==21 and len(va)==9
    assert all(int(data[i].metadata['frame_id'][5:])>=7 for i in va)


def test_precision90_metrics_respect_score_ties_and_missing_class():
    m=binary_metrics([1,0,1,0],[.9,.9,.8,.1])
    assert m['recall_at_precision90']==0 and m['threshold90'] is None
    m=binary_metrics([1,1,0,0],[.9,.8,.2,.1]);assert m['ap']==1 and m['auc']==1 and m['recall_at_precision90']==1
    assert binary_metrics([0,0],[.1,.2])['auc'] is None


def test_crop_bank_pickles_paths_and_indices_not_pixels(tmp_path):
    import pickle
    from aicup_solar.crop_bank import IndexedBank
    array=np.arange(100*32*32*3,dtype=np.uint8).reshape(100,32,32,3)
    path=tmp_path/'crops.npy';np.save(path,array)
    bank=IndexedBank(path,[5,2,9]);np.testing.assert_array_equal(bank[0],array[5])
    payload=pickle.dumps(bank)
    assert len(payload)<1000
    restored=pickle.loads(payload)
    np.testing.assert_array_equal(restored[:2],array[[5,2]])
