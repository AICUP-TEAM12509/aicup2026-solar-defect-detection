from types import SimpleNamespace
import numpy as np
import pytest
from shapely.geometry import box
from aicup_solar.schema import Instance
from aicup_solar.crack_audit import probability,short_side,diagnostic_rows,branch


def test_probability_recovery_is_label_aware_and_rejects_missing_values():
    assert probability(Instance(box(0,0,1,1),'crack',confidence=.2))==.2
    assert abs(probability(Instance(box(0,0,1,1),'solar_panel',confidence=.9))-.1)<1e-12
    with pytest.raises(ValueError):probability(Instance(box(0,0,1,1),'solar_panel'))


def test_short_side_is_rotation_invariant():
    from shapely.affinity import rotate
    assert short_side(box(0,0,20,8))==8
    assert abs(short_side(rotate(box(0,0,20,8),31))-8)<1e-10


def test_geometry_miss_and_classifier_miss_are_distinct():
    gt=SimpleNamespace(group_id='g',instances=[Instance(box(0,0,10,20),'crack',text=''),Instance(box(30,0,40,20),'crack',text=''),Instance(box(60,0,70,20),'crack',text='')])
    pred=SimpleNamespace(instances=[Instance(box(0,0,10,20),'solar_panel',confidence=.99),Instance(box(30,0,40,20),'crack',confidence=.9)])
    rows=diagnostic_rows(gt,pred,.1,0)
    assert [r['geometry_covered'] for r in rows]==[True,True,False]
    assert [r['pipeline_hit'] for r in rows]==[False,True,False]
    assert [r['soft_recall'] for r in rows]==[0,1,0]


def test_branch_thresholds_and_crack_only_median_are_fixed():
    def row(index,covered=True,hit=True):return dict(short_side=index+1,geometry_covered=covered,pipeline_hit=hit,soft_recall=float(hit))
    rows=[row(i,covered=i>=3,hit=i>=5) for i in range(10)]
    assert branch(rows)['selected']=='high_resolution'  # exactly30% missing is not >30%
    rows[3]['geometry_covered']=False
    assert branch(rows)['selected']=='segmentation'
    assert branch([row(i) for i in range(10)])['selected']=='stop_and_report'


def test_half_iou_boundary_counts_as_geometry_coverage():
    gt=SimpleNamespace(group_id='g',instances=[Instance(box(0,0,10,10),'crack',text='')])
    pred=SimpleNamespace(instances=[Instance(box(0,0,5,10),'crack',confidence=.5)])
    row=diagnostic_rows(gt,pred,.5,0)[0]
    assert row['geometry_covered'] and row['pipeline_hit']
    assert row['soft_recall']==.25
