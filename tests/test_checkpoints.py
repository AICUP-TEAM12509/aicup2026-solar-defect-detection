import json
from pathlib import Path
import pytest
from aicup_solar.checkpoints import resolve_checkpoint,validation_plan,write_index


def test_root_requires_explicit_best_last_and_preserves_paths(tmp_path):
    for name in ['best','last']:
        folder=tmp_path/name;folder.mkdir();(folder/'adapter_model.safetensors').write_bytes(b'fake')
    state=dict(step=12,epoch=2,status='complete',best=dict(step=6,metric='loss',value=-.25))
    index=write_index(tmp_path,state,dict(loss_scope='all_validation_tokens'))
    assert index['best']['score']==.25 and index['best']['step']==6 and index['last']['step']==12
    with pytest.raises(ValueError,match='explicit'):resolve_checkpoint(tmp_path,'vlm')
    assert resolve_checkpoint(tmp_path,'vlm','best')==tmp_path/'best'
    assert resolve_checkpoint(tmp_path,'vlm','last')==tmp_path/'last'
    assert resolve_checkpoint(tmp_path/'best','vlm')==tmp_path/'best'
    assert resolve_checkpoint(tmp_path,'baseline')==tmp_path


def test_no_validation_best_unavailable_and_legacy_explicit_last(tmp_path):
    (tmp_path/'last').mkdir()
    write_index(tmp_path,dict(step=2,epoch=0,status='complete',best=None),None)
    with pytest.raises(ValueError,match='unavailable'):resolve_checkpoint(tmp_path,'vlm','best')
    old=tmp_path/'old';old.mkdir();(old/'training-report.json').write_text('{}')
    with pytest.raises(ValueError,match='explicit'):resolve_checkpoint(old,'vlm')
    assert resolve_checkpoint(old,'vlm','last')==old
    with pytest.raises(ValueError,match='no best'):resolve_checkpoint(old,'vlm','best')


def test_text_selection_defaults_all_and_loss_preview_not_model_selection():
    full=validation_plan(100,dict(seed=3,selection_metric='text_score'))
    assert full['text_count']==100 and full['text_scope']=='all'
    preview=validation_plan(100,dict(seed=3))
    assert preview['text_count']==4 and not preview['text_is_selection_metric']
    assert preview['text_indices']!=[0,1,2,3]
    assert validation_plan(100,dict(seed=3))==preview
    subset=validation_plan(100,dict(seed=3,selection_metric='text_score',validation_text_limit=20))
    assert subset['text_count']==20 and subset['text_is_selection_metric'] and subset['text_scope']=='seeded_subset'
    with pytest.raises(ValueError):validation_plan(100,dict(seed=3,validation_text_limit=0))
