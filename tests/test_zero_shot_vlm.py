import numpy as np
import pytest
import torch
from aicup_solar.zero_shot_vlm import last_valid_hidden,yes_no_margin,empirical_rank,fusion_scores,group_ap,token_pair


def test_two_head_rows_equal_full_logprob_difference():
    torch.manual_seed(5);head=torch.nn.Linear(13,127);hidden=torch.randn(4,13)
    dense=torch.log_softmax(head(hidden),-1)
    np.testing.assert_allclose(yes_no_margin(hidden,head,(5,17)).detach(),(dense[:,5]-dense[:,17]).detach(),rtol=1e-5,atol=1e-6)


def test_last_real_token_with_left_and_right_padding():
    hidden=torch.arange(2*5*3).reshape(2,5,3)
    mask=torch.tensor([[0,0,1,1,1],[1,1,1,0,0]])
    torch.testing.assert_close(last_valid_hidden(hidden,mask),torch.stack([hidden[0,4],hidden[1,2]]))
    with pytest.raises(ValueError):last_valid_hidden(hidden,torch.zeros_like(mask))


def test_frozen_cdf_is_not_refit_on_test_distribution():
    ref=np.array([0,1,1,2]);np.testing.assert_allclose(empirical_rank([-100,1,100],ref),[0,.5,1])
    separate=empirical_rank([1],ref)[0]
    assert empirical_rank([1,2,3,4,5,6],ref)[0]==separate


def test_gate_never_changes_outside_band_or_discards_z8():
    z=np.array([3.99,4,6,7.99,8,20]);v=np.array([100,-100,0,100,-100,-100])
    out=fusion_scores(v,z,gate=True)['band_gate']
    np.testing.assert_array_equal(out[[0,4,5]],z[[0,4,5]])
    assert out[1]==4 and out[2]==6 and out[3]<=8
    assert (out>=7.5)[4:].all()


def test_ap_reports_normal_only_groups_as_undefined():
    r=group_ap([0,1,0,0],[0,.9,.1,.2],['a','a','b','b'])
    assert r['groups']['b']['ap'] is None and r['macro_ap']==1 and r['positive_groups']==1


def test_multi_token_answers_are_rejected_instead_of_silently_truncated():
    class Tokenizer:
        def encode(self,text,**kwargs):return [1,2] if text=='yes' else [3]
    with pytest.raises(ValueError,match='single-token'):token_pair(Tokenizer())


def test_eo_soft_score_internal_target_rename_matches_official():
    import runpy
    from pathlib import Path
    from types import SimpleNamespace
    from shapely.geometry import box
    from aicup_solar.schema import Instance
    from aicup_solar.official_scoring import evaluate
    runner=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/wp21_zero_shot.py'))
    gt=[Instance(box(0,0,10,10),'crack'),Instance(box(10,0,20,10),'solar_panel')]
    sample=SimpleNamespace(sample_id='synthetic',instances=gt)
    scorer=runner['soft_scorer']([sample],np.array([[0,0,1],[0,1,0]]),'EO')
    for code in range(4):
        hit=np.array([bool(code&(1<<j)) for j in range(2)])
        pred=[Instance(obj.polygon,'crack') for obj,keep in zip(gt,hit) if keep]
        expected=evaluate({'synthetic':gt},{'synthetic':pred})['per_class']['crack']
        for key,value in scorer.score(hit).items():assert value==pytest.approx(expected[key],abs=1e-12)
