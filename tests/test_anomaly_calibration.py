import numpy as np
from aicup_solar.anomaly_calibration import summary,curve,compromise


def test_threshold_curve_matches_direct_confusion_and_score_ties():
    y=np.array([1,0,1,0]);p=np.array([.9,.9,.7,.1]);thresholds=[.1,.7,.9,1]
    actual=curve(y,p,thresholds)
    for i,t in enumerate(thresholds):
        pred=p>=t;tp=int((pred&(y==1)).sum())
        assert actual['tp'][i]==tp and actual['pred'][i]==pred.sum()
        assert actual['f1'][i]==2*tp/(y.sum()+pred.sum())
    assert summary(y,p)['precision90'] is None


def test_no_global_threshold_can_be_presented_as_precision90_when_infeasible():
    y=np.array([1,0,1,0]);p=np.array([.9,.8,.7,.1])
    result=compromise(y,p*.001,y,p)
    assert not result['precision90_both_feasible']
    assert result['balanced']['threshold']==result['threshold']
    s=summary(y,p)
    assert s['best_f1']['threshold']==.7 and s['best_f1']['f1']==.8
    assert s['precision90']['threshold']==.9


def test_balanced_f1_and_precision90_policies_are_not_silently_conflated():
    y=np.array([1,1,0,1,0]);p=np.array([.99,.8,.85,.7,.1])
    result=compromise(y,p,y,p)
    assert result['precision90_both_feasible'] and result['threshold']==.99
    assert result['balanced']['threshold']==.7
    assert result['balanced']['source']['f1']>result['source']['f1']
