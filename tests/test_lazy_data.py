from dataclasses import replace
import numpy as np
import pytest
from aicup_solar.synthetic import generate_samples,generate_lazy_dataset
from aicup_solar.schema import samples_to_json,samples_from_json,resolve_image,ImageSource


def test_lazy_dataset_shapes_imbalance_and_roundtrip(tmp_path):
    a=generate_lazy_dataset(tmp_path/'a',count=6,size=(65,99),ir_size=(33,50),instances_per_image=8,class_probabilities=(1.,0.,0.),seed=7)
    b=generate_lazy_dataset(tmp_path/'b',count=6,size=(65,99),ir_size=(33,50),instances_per_image=8,class_probabilities=(1.,0.,0.),seed=7)
    text=samples_to_json(a);loaded=samples_from_json(text)
    assert '"kind": "array"' not in text and len(text)<100000
    for s,t,u in zip(a,b,loaded):
        assert len(s.instances)==8 and {i.label for i in s.instances}=={'synthetic_spot'}
        assert isinstance(s.images['rgb'],ImageSource)
        np.testing.assert_array_equal(resolve_image(s,'ir'),resolve_image(t,'ir'))
        np.testing.assert_array_equal(resolve_image(s,'rgb'),resolve_image(u,'rgb'))
        assert np.load(s.metadata['raw_ir_path']).shape==(33,50)
    with pytest.raises(ValueError):generate_samples(instances_per_image=101)
    with pytest.raises(ValueError):generate_samples(class_probabilities=(1,1,1))


def test_lazy_crops_match_eager_and_no_resolver_double_reads(tmp_path):
    import yaml
    from pathlib import Path
    from aicup_solar.text_pipeline import paired_crops
    from aicup_solar.segmentation import input_image
    samples=generate_lazy_dataset(tmp_path/'data',count=2,size=(129,257),ir_size=(64,128),instances_per_image=3)
    config=yaml.safe_load(Path('configs/text_train.yaml').read_text())['vlm']
    s=samples[0];eager=replace(s,images={name:resolve_image(s,name).copy() for name in s.images})
    a,ab=paired_crops(s,s.instances[0],config['inputs']);b,bb=paired_crops(eager,eager.instances[0],config['inputs'])
    assert ab==bb
    for x,y in zip(a,b):np.testing.assert_array_equal(np.asarray(x),np.asarray(y))
    seg=yaml.safe_load(Path('configs/seg_native.yaml').read_text())
    np.testing.assert_array_equal(input_image(s,seg)[0],input_image(eager,seg)[0])


def test_oof_fingerprint_detects_overwritten_lazy_image(tmp_path):
    from pathlib import Path
    from aicup_solar.cross_validation import run_oof
    samples=generate_lazy_dataset(tmp_path/'data',count=4,size=(128,128),ir_size=(64,64),instances_per_image=1)
    calls=[]
    def training(samples,fold,config,repo):
        path=Path(config['output']);path.mkdir(parents=True);weight=path/'fake.pt';weight.write_bytes(b'fake')
        calls.append(1);return dict(weights=str(weight))
    def prediction(samples,*args):return [[] for s in samples]
    config=dict(output=str(tmp_path/'oof'),split=dict(n_splits=2,seed=7),prediction=dict(conf=.01))
    run_oof(samples,config,Path.cwd(),train_fn=training,predict_fn=prediction)
    path=samples[0].images['rgb'].uri[4:];image=np.load(path).copy();image[0,0,0]^=1;np.save(path,image)
    with pytest.raises(ValueError,match='changed'):run_oof(samples,config,Path.cwd(),train_fn=training,predict_fn=prediction)
    assert len(calls)==2
