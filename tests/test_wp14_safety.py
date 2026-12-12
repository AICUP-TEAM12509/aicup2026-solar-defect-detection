import importlib.util,json
from pathlib import Path
from types import SimpleNamespace
import pytest


def runner():
    spec=importlib.util.spec_from_file_location('wp14_safety_test',Path(__file__).parents[1]/'scripts/wp14_relative_cnn.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def test_pin_refuses_to_bless_existing_banks_after_any_source_or_data_change(tmp_path):
    module=runner();(tmp_path/'banks').mkdir()
    identity=dict(manifest_sha='a',geometry_sha='b',dependencies={'script':'c'})
    (tmp_path/'identity.json').write_text(json.dumps(identity|dict(spec_sha256='previous')))
    module.protect_existing_inputs(tmp_path,identity)
    for replacement in [identity|dict(manifest_sha='changed'),identity|dict(geometry_sha='changed'),identity|dict(dependencies={'script':'changed'})]:
        with pytest.raises(FileExistsError,match='new --out'):module.protect_existing_inputs(tmp_path,replacement)


def test_partial_checkpoint_is_never_overwritten_or_retrained(tmp_path):
    module=runner();folder=tmp_path/'models';folder.mkdir();weights=folder/'wp14-baseline-protected-s42-v1.pt';weights.write_bytes(b'protected')
    (tmp_path/'identity.json').write_text('{}')
    with pytest.raises(FileExistsError,match='refusing to overwrite'):
        module.train_one(SimpleNamespace(out=tmp_path),'baseline',['G01'],42,[],[],[],'protected')
    assert weights.read_bytes()==b'protected'
