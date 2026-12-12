from types import SimpleNamespace
from pathlib import Path
import json
from shapely.geometry import box
from aicup_solar.schema import Sample,Instance,ImageSource,samples_to_json
from aicup_solar import provenance,module_cache
from test_wp8_audit import script


def test_unchanged_cache_reuses_scores_and_sentences_without_model_or_image_io(tmp_path,monkeypatch):
    cli=script('pipeline');(tmp_path/'prepared').mkdir();weight=tmp_path/'fake.pt';weight.write_bytes(b'synthetic-weight')
    samples=[Sample(m,{'image':ImageSource(str(tmp_path/f'{m}.png'),(8,12,3),'uint8')},(8,12),[Instance(box(1,1,5,6),'solar_panel',confidence=.9)],synthetic=True,metadata=dict(modality=m)) for m in ['EO','IR']]
    samples=provenance.attach(samples,'original',dict(artifacts=provenance.artifacts([weight])))
    (tmp_path/'prepared/test.json').write_text(samples_to_json(samples),encoding='utf-8')
    raw={s.sample_id:dict(anomaly=[.8],causes=[[1.]],names=['synthetic-cause']) for s in samples}
    sentences={(label,'synthetic-cause'):'synthetic description' for label in ['crack','hotspot']}
    cache=tmp_path/'raw.json';cache.write_text(module_cache.dumps(samples,raw,sentences,cli.settings()),encoding='utf-8')
    def forbidden(*args,**kwargs):raise AssertionError('Unchanged cache must not load models/images or reselect text')
    monkeypatch.setattr(cli,'Models',forbidden);monkeypatch.setattr(cli.ms,'read_rgb',forbidden);monkeypatch.setattr(cli,'representative_sentences',forbidden)
    class Exporter:
        def __init__(self,*args):self.last_check=dict(exit_code=0)
    monkeypatch.setattr(cli,'OfficialExporter',Exporter)
    def export(samples,predictions,exporter,path,**kwargs):path.write_text('{}')
    monkeypatch.setattr(cli,'export_submission',export)
    args=SimpleNamespace(root=tmp_path,name='synthetic-cache',tag='final',limit=0,thr_eo=[.5],thr_ir=[.5],geometry_cache=cache,force_reclassify=False)
    cli.test(args)
    out=tmp_path/'submissions/synthetic-cache'
    actual,values,pool,config=module_cache.loads((out/'raw-probabilities.json').read_text(encoding='utf-8'))
    assert pool==sentences and [s.instances[0].label for s in actual]==['crack','hotspot']
    assert all(s.instances[0].text=='synthetic description' for s in actual)
