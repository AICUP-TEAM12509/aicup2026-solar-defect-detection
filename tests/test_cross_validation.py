from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest
import yaml
from aicup_solar.synthetic import generate_samples
from aicup_solar.seg_ensemble import ProbabilityInstance, undo_flip, fuse_views, instantiate
from aicup_solar.cross_validation import run_oof, search_holdout


def detection():
    p = np.zeros((128,128), np.float32)
    p[10:30,20:40] = .8
    return ProbabilityInstance(p, .9, "fake", (20,10,40,30))


def test_flip_probability_alignment_missing_views_and_instances():
    d = detection()
    for view in ("h","v","hv"):
        restored = undo_flip(undo_flip(d,view),view)
        np.testing.assert_array_equal(restored.probability, d.probability)
        assert restored.bbox == d.bbox
    fused = fuse_views([[d],[d],[]])
    np.testing.assert_allclose(fused[0].dense(), d.probability*2/3)
    assert fused[0].confidence == pytest.approx(.6)
    assert len(fuse_views([[d,d],[d,d]])) == 2
    sample = generate_samples(1)[0]
    assert len(instantiate([sample],[fused],conf=.5,mask_threshold=.5)[0].instances) == 1
    assert not instantiate([sample],[fused],conf=.7)[0].instances


def test_oof_resume_preserves_completed_training_and_rejects_changes(tmp_path):
    samples = generate_samples(8, seed=2)
    calls=[]
    failed=[False]
    def training(samples,fold,config,repo):
        calls.append(tuple(fold.val_indices))
        directory=Path(config['output']);directory.mkdir(parents=True)
        weight=directory/'fake.bin';weight.write_bytes(b'test fake, never model weights')
        return dict(weights=str(weight))
    def prediction(validation,*args):
        if not failed[0]:
            failed[0]=True
            raise RuntimeError('simulated prediction interruption')
        return [[detection()] for sample in validation]
    config=dict(output=str(tmp_path),split=dict(n_splits=2,seed=0),prediction=dict(conf=.01))
    with pytest.raises(RuntimeError,match='interruption'):
        run_oof(samples,config,Path.cwd(),train_fn=training,predict_fn=prediction)
    predictions,_,state=run_oof(samples,config,Path.cwd(),train_fn=training,predict_fn=prediction)
    assert len(calls)==2 and len(predictions)==8
    from aicup_solar.provenance import lineage
    sources=lineage(predictions)
    assert len(sources)==2 and sum(s['sample_count'] for s in sources)==8
    assert all(g['branches']['segmentation']['tta']==['identity'] for g in sources)
    run_oof(samples,config,Path.cwd(),train_fn=training,predict_fn=prediction)
    assert len(calls)==2
    with pytest.raises(ValueError,match='changed'):
        run_oof(samples,config|{'extra':1},Path.cwd(),train_fn=training,predict_fn=prediction)


def test_holdout_report_evaluated_once_and_no_group_overlap():
    samples=generate_samples(4)
    calls=[]
    def score(truth,pred):
        calls.append([s.sample_id for s in truth])
        return sum(len(s.instances) for s in pred)
    grid=dict(conf=[.1,.95],mask_threshold=[.4,.9],min_area=[1],simplify_tolerance=[0])
    r=search_holdout(samples[:2],[[detection()]]*2,samples[2:],[[detection()]]*2,grid,score)
    assert len(r['grid'])==4 and len(calls)==5 and calls[-1]==[s.sample_id for s in samples[2:]]
    with pytest.raises(ValueError,match='group overlap'):
        search_holdout(samples[:1],[[detection()]],samples[1:2],[[detection()]],grid,score)


def test_search_geometry_reuse_matches_bruteforce_every_row(monkeypatch):
    import itertools,functools
    import aicup_solar.cross_validation as cv
    samples=generate_samples(4)
    probs=[[detection()]]*2
    grid=dict(conf=[.1,.95],mask_threshold=[.4,.9],min_area=[1,500],simplify_tolerance=[0,1])
    def score(gt,pred):return sum(i.polygon.area+i.confidence for s in pred for i in s.instances)
    keys=sorted(grid);expected=[]
    original=cv.instantiate
    for values in itertools.product(*(grid[k] for k in keys)):
        params=dict(zip(keys,values));expected.append(dict(parameters=params,tuning_score=score(samples[:2],original(samples[:2],probs,**params))))
    calls=[]
    @functools.wraps(original)
    def spy(samples,*args,**kwargs):
        if samples:calls.append(1)
        return original(samples,*args,**kwargs)
    monkeypatch.setattr(cv,'instantiate',spy)
    result=search_holdout(samples[:2],probs,samples[2:],probs,grid,score)
    assert result['grid']==expected and len(calls)==5
    assert result['selected']==max(expected,key=lambda r:r['tuning_score'])['parameters']
    with pytest.raises(ValueError,match='Invalid postprocessing'):
        search_holdout(samples[:2],probs,samples[2:],probs,{'conf':[2.]},score)


@pytest.mark.slow
def test_real_native_oof_tta_and_nested_search():
    import os,time
    from aicup_solar.cross_validation import nested_search
    root=Path(os.environ.get('AICUP_DATA_ROOT','D:/aicup-solar' if os.name=='nt' else '/mnt/d/aicup-solar'))
    samples=generate_samples(12,seed=7)
    config=yaml.safe_load(Path('configs/seg_native.yaml').read_text())
    config.update(output=str(root/'runs'/f'wp4-cv-{time.time_ns()}'),model=str(root/'yolo11n-seg.pt'),
        ledger=str(root/'runs/wp4-ledger.jsonl'),tta=['identity','h','v'])
    start=time.perf_counter()
    predictions,probabilities,state=run_oof(samples,config,Path.cwd())
    assert len(predictions)==12 and all(p is not None for p in probabilities)
    _,again,_=run_oof(samples,config,Path.cwd())
    for a,b in zip(probabilities,again):
        for x,y in zip(a,b): np.testing.assert_array_equal(x.probability,y.probability)
    weights=[s['training']['weights'] for s in state['folds'].values()]
    from aicup_solar.seg_ensemble import predict_probabilities
    merged=predict_probabilities(samples[:1],config,weights,Path.cwd())
    assert merged[0]
    config.update(output=config['output']+'-nested',search_grid=dict(conf=[.001,.05],mask_threshold=[.4,.6],min_area=[1,8],simplify_tolerance=[0,1]))
    from aicup_solar.scoring import evaluate,placeholder_greedy_iou,placeholder_detection_f1,placeholder_exact_text,placeholder_macro_mean,weighted_total
    def score(gt,pred):
        return evaluate(gt,pred,matcher=placeholder_greedy_iou,localization=placeholder_detection_f1,
            text=placeholder_exact_text,combine=weighted_total(1,0),aggregate=placeholder_macro_mean,
            scoring_name='placeholder',is_placeholder=True)['overall']['total']
    result=nested_search(samples,config,Path.cwd(),score)
    assert len(result['grid'])==16
    print(json.dumps(dict(seconds=time.perf_counter()-start,output=config['output'],heldout_score=result['heldout_score'])))
