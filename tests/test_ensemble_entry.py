import json,os,shutil,subprocess,sys,time
from pathlib import Path
import pytest
import yaml


def test_member_settings_hash_every_member_and_merge_prediction(tmp_path):
    from aicup_solar.seg_ensemble import ensemble_source,member_settings
    from aicup_solar.provenance import check_artifacts
    a=tmp_path/'a.pt';b=tmp_path/'b.pt';a.write_bytes(b'a');b.write_bytes(b'b')
    config=dict(prediction=dict(conf=.01,imgsz=128),tta=['identity','h'])
    specs=[str(a),dict(weights=str(b),config=dict(prediction=dict(imgsz=160)))]
    source=ensemble_source(config,specs)
    assert len(source['artifacts'])==2 and len(source['members'])==2
    assert source['members'][0]['config_sha256']!=source['members'][1]['config_sha256']
    assert member_settings(config,specs[1])['prediction']==dict(conf=.01,imgsz=160)
    b.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):check_artifacts(source['artifacts'])


@pytest.mark.slow
def test_ensemble_cli_text_baseline_export():
    from aicup_solar.synthetic import generate_samples
    from aicup_solar.schema import samples_to_json,samples_from_json
    from aicup_solar.text_pipeline import fit_representatives,configured_scorer
    from aicup_solar.provenance import lineage
    root=Path(os.environ.get('AICUP_DATA_ROOT','D:/aicup-solar' if os.name=='nt' else '/mnt/d/aicup-solar'))
    output=root/'runs'/f'wp5-export-{time.time_ns()}';output.mkdir(parents=True)
    weights=sorted(root.glob('runs/wp4-cv-*/fold-*/attempt-*/train/weights/best.pt'))[:2]
    assert len(weights)==2
    models=[]
    for index,weight in enumerate(weights):
        path=output/f'model-{index}.pt';shutil.copyfile(weight,path);models.append(str(path))
    samples=generate_samples(12,seed=7);validation=samples[8:10]
    data=output/'samples.json';data.write_text(samples_to_json(validation),encoding='utf-8')
    config=yaml.safe_load(Path('configs/seg_cv.yaml').read_text())
    config.update(ledger=str(output/'ledger.jsonl'),tta=['identity','h'],ensemble_models=[models[0],dict(weights=models[1],config=dict(prediction=dict(imgsz=160)))])
    path=output/'ensemble.yaml';path.write_text(yaml.safe_dump(config))
    repo=Path(__file__).resolve().parents[1]
    def run(name,*args):subprocess.run([sys.executable,str(repo/'scripts'/name),*map(str,args)],check=True)
    began=time.perf_counter()
    run('ensemble_seg.py','--data',data,'--config',path,'--output',output/'seg.json')
    pred=samples_from_json((output/'seg.json').read_text());sources=lineage(pred)
    assert len(sources)==1 and len(sources[0]['branches']['segmentation']['members'])==2
    baseline=output/'baseline';baseline.mkdir()
    pool=fit_representatives(samples[:8],configured_scorer(dict(kind='placeholder_exact')))
    (baseline/'representatives.json').write_text(json.dumps([dict(key=k,text=v) for k,v in pool.items()]))
    text_config=yaml.safe_load(Path('configs/text_baseline.yaml').read_text());text_config['ledger']=str(output/'ledger.jsonl')
    (output/'text.yaml').write_text(yaml.safe_dump(text_config))
    run('predict_text.py','--data',output/'seg.json','--config',output/'text.yaml','--checkpoint',baseline,'--output',output/'text.json')
    export_config=yaml.safe_load(Path('configs/export_demo.yaml').read_text());export_config['ledger']=str(output/'ledger.jsonl')
    (output/'export.yaml').write_text(yaml.safe_dump(export_config))
    run('export_submission.py','--expected',data,'--predictions',output/'text.json','--config',output/'export.yaml','--output',output/'demo.json')
    rows=[json.loads(r) for r in (output/'ledger.jsonl').read_text().splitlines()]
    submission=next(r for r in rows if r['kind']=='submission')
    assert len(json.loads(submission['notes'])['model_lineage'])==1
    report=dict(seconds=time.perf_counter()-began,export_sha256=submission['file_sha256'],samples=len(validation),models=2,views=2)
    (output/'smoke.json').write_text(json.dumps(report));print(report)
