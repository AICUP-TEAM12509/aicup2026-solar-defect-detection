import numpy as np
import pytest
from test_wp8_audit import script


def test_config_snapshot_is_copied_and_final_models_cannot_leak_into_oof(tmp_path):
    cli=script('pipeline');values=cli.settings()
    values['classifier']['EO']['anomaly_checkpoint']='synthetic-final.pt'
    cli.CONFIG_VALUES=values
    changed=cli.settings();changed['anomaly_threshold']['EO']=.123
    assert cli.settings()['anomaly_threshold']['EO']==.5
    with pytest.raises(ValueError,match='cannot be used for OOF'):cli.Models(tmp_path,'EO','fold0')


def test_pipeline_relative_crops_equal_training_difference_definition():
    cli=script('pipeline');image=np.empty((16,32,3),np.uint8);image[:,:16]=200;image[:,16:]=80
    quads=[np.array([[0,0],[15,0],[15,15],[0,15]],float),np.array([[16,0],[31,0],[31,15],[16,15]],float)]
    crops=cli.classifier_crops(image,quads,(16,16),0,True)
    assert (crops[0]==188).all() and (crops[1]==68).all()


def test_new_checkpoint_cannot_silently_receive_wrong_crop_contract():
    cli=script('pipeline')
    identity=dict(arch='resnet34',bank=dict(size=[96,160],margin=0.),recipe='margin0',classes=1,task='binary')
    expected=dict(arch='resnet34',size=[96,160],margin=0.,relative=False,classes=1,task='binary')
    cli.classifier_identity(identity,expected)
    with pytest.raises(ValueError,match='input contract mismatch'):cli.classifier_identity(identity,expected|dict(margin=.25))
    with pytest.raises(ValueError,match='input contract mismatch'):cli.classifier_identity(identity,expected|dict(relative=True))
    cli.classifier_identity(None,expected)  # legacy raw state dictionaries remain usable


@pytest.mark.parametrize('override',[False,True])
def test_cli_uses_selected_config_thresholds_and_explicit_override(tmp_path,monkeypatch,override):
    import sys,yaml
    from types import SimpleNamespace
    cli=script('pipeline');path=tmp_path/'candidate.yaml'
    values=cli.settings();values['anomaly_threshold']=dict(EO=.123,IR=.456)
    path.write_text(yaml.safe_dump(values),encoding='utf-8')
    argv=['pipeline.py','test','--config',str(path)]+(['--thr-ir','.2'] if override else [])
    monkeypatch.setattr(sys,'argv',argv)
    monkeypatch.setattr(cli,'sys',SimpleNamespace(flags=SimpleNamespace(isolated=True)))
    captured=[];monkeypatch.setattr(cli,'test',captured.append)
    cli.main();a=captured[0]
    assert a.thr_eo==[.123] and a.thr_ir==([.2] if override else [.456])


def test_geometry_cache_reuses_exact_quad_vertices_without_refitting():
    from shapely.geometry import Polygon
    cli=script('pipeline');points=np.array([[1.1234567,2.98765],[20.2,3.4],[18.7,15.8],[2.3,17.1]],np.float64)
    np.testing.assert_array_equal(cli.cached_quads([Polygon(points)])[0],points.astype(np.float32))
    with pytest.raises(ValueError,match='quadrilaterals'):cli.cached_quads([Polygon([[0,0],[1,0],[0,1]])])
