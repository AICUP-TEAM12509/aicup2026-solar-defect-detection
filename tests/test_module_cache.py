from dataclasses import replace
import json
import numpy as np
import pytest
from shapely.geometry import box
from aicup_solar.schema import Sample,Instance
from aicup_solar import module_cache,provenance


def test_cache_roundtrip_preserves_vectors_frozen_text_and_lineage(tmp_path):
    weight=tmp_path/'weights.txt';weight.write_text('synthetic weights')
    sample=Sample('synthetic',{'image':np.zeros((8,12,3),np.uint8)},(8,12),[Instance(box(1,1,4,4),'solar_panel',confidence=.8)],synthetic=True)
    sample=provenance.attach([sample],'model',dict(artifacts=provenance.artifacts([weight])))[0]
    raw={'synthetic':dict(anomaly=[.2],causes=[[.1,.9]],names=['a','b'])}
    payload=module_cache.dumps([sample],raw,{('crack','a'):'synthetic sentence'}, {'split':{}})
    samples,actual,sentences,config=module_cache.loads(payload)
    assert actual==raw and sentences[('crack','a')]=='synthetic sentence'
    assert samples[0].instances[0].polygon.equals(sample.instances[0].polygon)
    weight.write_text('changed')
    with pytest.raises(ValueError,match='changed'):module_cache.loads(payload)


def test_cache_rejects_truncated_nonfinite_or_out_of_range_probabilities():
    s=Sample('synthetic',{'image':np.zeros((8,12,3),np.uint8)},(8,12),[Instance(box(1,1,4,4))],synthetic=True)
    for p,c in [([],[[.1,.9]]),([.2],[[.5]]),([float('nan')],[[.1,.9]]),([1.1],[[.1,.9]]),([.2],[[float('nan'),.9]])]:
        with pytest.raises(ValueError):module_cache.dumps([s],{'synthetic':dict(anomaly=p,causes=c,names=['a','b'])},{},{})


def test_reassembly_changes_only_global_threshold_and_never_loads_models(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from test_wp8_audit import script
    from aicup_solar.submission import InternalJSONExporter
    from aicup_solar.schema import samples_from_json
    cli=script('pipeline')
    weight=tmp_path/'weights.txt';weight.write_text('synthetic')
    sample=Sample('synthetic',{'image':np.zeros((8,12,3),np.uint8)},(8,12),[Instance(box(1,1,4,4),'solar_panel',confidence=.8)],synthetic=True,metadata=dict(modality='EO'))
    sample=provenance.attach([sample],'model',dict(artifacts=provenance.artifacts([weight])))[0]
    raw={'synthetic':dict(anomaly=[.2],causes=[[.1,.9]],names=['a','b'])}
    cache=tmp_path/'raw.json';cache.write_text(module_cache.dumps([sample],raw,{('crack','b'):'frozen synthetic text'},{}))
    def forbidden(*args,**kwargs):raise AssertionError('Reassembly attempted model load')
    monkeypatch.setattr(cli,'Models',forbidden)
    exporter=InternalJSONExporter();exporter.last_check=dict(exit_code=0)
    monkeypatch.setattr(cli,'OfficialExporter',lambda _:exporter)
    for threshold,label in [(.2,'crack'),(.21,'solar_panel')]:
        name='threshold-'+str(threshold)
        cli.reassemble(SimpleNamespace(root=tmp_path,name=name,cache=cache,thr_eo=[threshold],thr_ir=[.5]))
        out=samples_from_json((tmp_path/'submissions'/name/'predictions.json').read_text())[0]
        assert out.instances[0].label==label
        assert out.instances[0].polygon.equals(sample.instances[0].polygon)
        assert out.instances[0].text==('frozen synthetic text' if label=='crack' else None)
