import math
import numpy as np
import pytest
from aicup_solar.official_scoring import evaluate,class_image,aggregate_text,sentence_score


def obj(points,label='crack',reason=None):return dict(points=points,label=label,reason=reason)


def example():
    # Scale-free construction; fixtures contain no private annotations or text.
    gt=[obj([[0,0],[20,20]]),obj([[40,0],[60,20]])]
    pred=[obj([[0,0],[20,16]]),obj([[0,0],[20,10]]),obj([[10,0],[60,20]])]
    return gt,pred


def test_readme_localization_worked_example():
    gt,pred=example();values=class_image(gt,pred)
    np.testing.assert_allclose(values['recall'],[.64,.4]);np.testing.assert_allclose(values['precision'],[.8,0,.32])
    result=evaluate({'synthetic':gt},{'synthetic':pred})
    assert result['per_class']['crack']['recall']==pytest.approx(.52)
    assert result['per_class']['crack']['precision']==pytest.approx(1.12/3)
    assert result['details']['TIoU_crack']==pytest.approx(.4346,abs=5e-5)


def test_readme_localization_invalid_prediction_example():
    gt,pred=example();pred.append(obj([[0,0],[2,0],[4,0]]))
    assert evaluate({'s':gt},{'s':pred})['unrounded']['TIoU_crack']==pytest.approx(.364)


def test_intersection_tie_not_iou_and_precision_dedup():
    gt=[obj([[0,0],[10,10]])];pred=[obj([[0,0],[20,10]]),obj([[0,0],[10,10]])]
    values=class_image(gt,pred)
    np.testing.assert_allclose(values['recall'],[.5]);np.testing.assert_allclose(values['precision'],[0,1])
    assert values['matches']==[(0,1)]


def test_other_gt_penalty_uses_union_and_matching_tie_order():
    gt=[obj([[0,0],[10,10]]),obj([[10,0],[20,10]]),obj([[10,0],[20,10]])]
    values=class_image(gt,[obj([[0,0],[20,10]])])
    assert values['precision'][0]==pytest.approx(.25) and values['matches']==[(0,0)]
    duplicate=[obj([[0,0],[10,10]])]*2
    assert class_image(duplicate,duplicate)['matches']==[(0,0),(1,1)]


def test_missing_class_invalid_only_and_subset_rules():
    gt={'s':[obj([[0,0],[10,10]],'solar_panel')]}
    pred={'s':gt['s']+[obj([[0,0],[1,0],[2,0]])]}
    assert evaluate(gt,pred)['unrounded']['F1_TIoU']==.5
    assert evaluate(gt,pred,subset=[])['score']==0
    assert evaluate({'s':[]},{'s':[]})['score']==0


def test_readme_text_general_example():
    result=aggregate_text(['a']*4+['b']*2,dict(a=[.8,.6,0],b=[.7,.5]))
    assert result['raw']==pytest.approx(.525) and result['F1_TEXT']==pytest.approx(.5625)


def test_readme_text_missing_category_example():
    assert aggregate_text(['a','b'],dict(a=[.8,.6,0]))['raw']==0


def test_readme_text_nonpositive_category_example():
    assert aggregate_text(['a','b'],dict(a=[.8,.6,0],b=[.1,-.2]))['raw']==0


def test_readme_text_below_floor_example():
    result=aggregate_text(['a','b'],dict(a=[.8,.6,0],b=[.2,.2]))
    assert result['raw']==pytest.approx(.28) and result['F1_TEXT']==0


@pytest.mark.parametrize('raw,expected',[(0,0),(.3,0),(.4,.25),(.5,.5),(.6,.75),(.7,1),(1,1)])
def test_readme_text_rescaling_table(raw,expected):
    assert aggregate_text(['a'],dict(a=[raw]))['F1_TEXT']==pytest.approx(expected)


def test_blank_and_zero_width_keep_negative_and_nonfinite_to_zero():
    calls=[]
    def scorer(candidate,refs):calls.append(candidate);return -1.21
    for blank in [None,'',' \t\n\u3000\u00a0']:assert sentence_score(blank,['synthetic'],scorer)==0
    assert not calls and sentence_score(' \u200b ',['synthetic'],scorer)==-1.21 and calls==['\u200b']
    assert sentence_score('synthetic',['synthetic'],lambda *a:math.nan)==0


def test_total_uses_unrounded_components_and_unmatched_gt_not_zero():
    gt={'s':[obj([[0,0],[10,10]],reason='synthetic'),obj([[20,0],[30,10]],reason='synthetic')]}
    pred={'s':[obj([[0,0],[10,10]],reason='synthetic')]}
    result=evaluate(gt,pred,cause=lambda *a:'a',references={'a':['synthetic']},scorer=lambda *a:.6)
    assert result['text']['means']['a']==.6 and result['text']['matched_counts']['a']==1
    assert result['score']==.7*result['unrounded']['F1_TIoU']+.3*result['unrounded']['F1_TEXT']


def test_reason_proxy_training_only_medoids_and_unseen_assignment():
    from aicup_solar.reason_proxy import ReasonMatrix,ReasonProxy
    matrix=ReasonMatrix(['synthetic-a','synthetic-b','synthetic-c'],[[1,.8,.1],[.8,1,.2],[.1,.2,1]])
    proxy=ReasonProxy(matrix,['synthetic-a']*3+['synthetic-b'],2)
    assert set(proxy.known)=={'synthetic-a','synthetic-b'} and 'synthetic-c' not in proxy.known
    assert matrix.medoid(['synthetic-a']*3+['synthetic-b'])=='synthetic-a'
    assert proxy.category('synthetic-c') in proxy.references


@pytest.mark.slow
def test_real_official_bert_identity_and_zero_width():
    import os
    from pathlib import Path
    from aicup_solar.official_scoring import ChineseBERTScore
    location=Path('D:/aicup-solar/weights/bert-base-chinese' if os.name=='nt' else '/mnt/d/aicup-solar/weights/bert-base-chinese')
    scorer=ChineseBERTScore(location)
    synthetic='這是程式合成的測試句子。'
    assert scorer(synthetic,[synthetic])==pytest.approx(1,abs=1e-4)
    assert scorer('\u200b',[synthetic])==pytest.approx(-1.21022725,abs=1e-5)
