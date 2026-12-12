import copy
import numpy as np
from aicup_solar.blob_recall import cap,extract,score,select
from aicup_solar import ir_blob
from shapely.geometry import box


def test_original_score_matches_actual_detector_and_source_unchanged():
    rng=np.random.default_rng(7);rgb=rng.integers(0,256,(96,192,3),dtype=np.uint8);before=rgb.copy()
    for n in [3,8]:
        polygons=[box(2+i*20,4,20+i*20,85) for i in range(n)]
        f=extract(rgb,polygons)
        np.testing.assert_array_equal(score(f),ir_blob.module_scores(rgb,polygons)['z'])
    np.testing.assert_array_equal(rgb,before)


def test_cap_ties_and_second_threshold():
    np.testing.assert_array_equal(cap([10,10,20,19],8,20),[False,False,True,False])
    np.testing.assert_array_equal(cap([10,10],8,20),[True,False])
    np.testing.assert_array_equal(cap([30,21],8,20),[True,True])


def test_outer_labels_and_statistics_cannot_change_selected_parameters():
    import json
    from pathlib import Path
    spec=json.loads((Path(__file__).parents[1]/'configs/experiments/linick-wp13-ir-blob-recall.json').read_text())
    records=[]
    for group in ['G01','G02','G03']:
        f=extract(np.random.default_rng(4).integers(0,256,(96,192,3),dtype=np.uint8),[box(i*20,0,i*20+19,90) for i in range(8)])
        records.append(dict(group=group,y=np.array([1,0,0,0,0,0,0,0]),features=f))
    a=select(records,'G03',spec)
    other=copy.deepcopy(records);other[-1]['y']=1-other[-1]['y']
    for p in other[-1]['features']['peaks'].values():p[:]=999
    for d in ['centres','scales']:
        for key in other[-1]['features'][d]:other[-1]['features'][d][key]=999
    assert select(other,'G03',spec)==a


def test_uncapped_keeps_every_positive_and_exact_threshold():
    from aicup_solar.blob_recall import evaluate_uncapped
    r=[dict(group='G01',y=np.array([1,1,1,0],bool))]
    m=evaluate_uncapped(r,[np.array([8,9,10,7])],8,['G01'])
    assert m['all']['tp']==3 and m['all']['fp']==0 and m['all']['recall']==1


def test_recall_precision_guard_and_normal_false_positive_guard():
    from aicup_solar.blob_recall import recall_guards,metrics
    def measured(tp,fp,fn,normal_fp):
        positive=metrics(dict(tp=tp,fp=fp,fn=fn))
        return dict(all=metrics(dict(tp=tp,fp=fp+normal_fp,fn=fn)),groups=dict(G01=positive,G05=metrics(dict(tp=0,fp=normal_fp,fn=0))))
    p=dict(precision_retention=.95,normal_group_fp_factor=1.2)
    reference=measured(10,10,10,0)
    assert recall_guards(measured(15,15,5,0),reference,p)
    assert not recall_guards(measured(15,20,5,0),reference,p)
    assert not recall_guards(measured(15,15,5,1),reference,p)


def test_recall_selection_is_outer_source_isolated_and_has_no_cap():
    import json
    from pathlib import Path
    from aicup_solar.blob_recall import select_recall
    spec=json.loads((Path(__file__).parents[1]/'configs/experiments/linick-wp13-recall-no-cap.json').read_text())
    records=[]
    for group in ['G01','G02','G03']:
        f=extract(np.random.default_rng(5).integers(0,256,(96,192,3),dtype=np.uint8),[box(i*20,0,i*20+19,90) for i in range(8)])
        records.append(dict(group=group,y=np.array([1,1,0,0,0,0,0,0]),features=f))
    before=select_recall(records,'G03',spec)
    other=copy.deepcopy(records);other[-1]['y']=~other[-1]['y'].astype(bool)
    other[-1]['features']=None  # even unavailable held features must not affect selection
    assert select_recall(other,'G03',spec)==before
    assert 'second' not in before[0] and 'cap' not in before[0]
