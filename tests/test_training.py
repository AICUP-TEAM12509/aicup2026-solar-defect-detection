import random
from pathlib import Path
import numpy as np
import pytest
import torch
from aicup_solar.training import seed_everything, run_training
from aicup_solar.synthetic import generate_samples
from aicup_solar.text_pipeline import paired_crops


def toy_run(output, resume=None, stop=None):
    seed_everything(31)
    model=torch.nn.Sequential(torch.nn.Linear(3,6),torch.nn.Dropout(.3),torch.nn.Linear(6,1))
    config=dict(epochs=3,gradient_accumulation=3,seed=31,learning_rate=.01,
        warmup_steps=2,lr_schedule='cosine',max_grad_norm=.5,save_every=1,validate_every=2)
    def loss(index,training):
        x=torch.tensor([[index/7,np.random.normal(),random.random()]],dtype=torch.float32)
        return (model(x)-.4).square().mean()
    def validation(model):
        # Consume all three RNGs to prove validation cannot perturb training.
        random.random();np.random.normal();torch.rand(3)
        return dict(loss=.5,text_score=.25,examples=['fake'])
    state=run_training(model,loss,7,config,output,identity='test-data',validation_fn=validation,
        resume=resume,stop_after_steps=stop)
    return model,state


def test_resumed_training_matches_uninterrupted_with_dropout_and_rng(tmp_path):
    full,state=toy_run(tmp_path/'full')
    _,partial=toy_run(tmp_path/'resume',stop=4)
    assert partial['status']=='interrupted'
    resumed,again=toy_run(tmp_path/'resume',resume=tmp_path/'resume/last/checkpoint.pt')
    for a,b in zip(full.parameters(),resumed.parameters()): torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    assert state['history']==again['history'] and state['validation']==again['validation']
    orders=[[i for row in state['history'] if row['epoch']==epoch for i in row['indices']] for epoch in range(3)]
    assert all(sorted(order)==list(range(7)) for order in orders)
    assert orders[0]!=orders[1] and state['best'] is not None
    saved=torch.load(tmp_path/'resume/last/checkpoint.pt',weights_only=False)
    assert saved['optimizer']['state'] and saved['scheduler']['last_epoch']==9


def test_crop_jitter_reproducible_aligned_and_no_validation_jitter():
    samples=generate_samples(1,seed=2);s=samples[0];i=s.instances[0]
    inputs=[dict(name='rgb',channels=[0,1,2],scaling=dict(method='identity_uint8')),
            dict(name='ir',channels=[0],scaling=dict(method='fixed_range',range=[0,65535]))]
    a,ab=paired_crops(s,i,inputs,jitter=dict(translation=.2,scale=.2),rng=np.random.default_rng(4))
    b,bb=paired_crops(s,i,inputs,jitter=dict(translation=.2,scale=.2),rng=np.random.default_rng(4))
    assert ab==bb and a[0].size==a[1].size
    np.testing.assert_array_equal(np.array(a[0]),np.array(b[0]))
    _,original=paired_crops(s,i,inputs)
    assert original==paired_crops(s,i,inputs)[1]


@pytest.mark.slow
def test_real_vlm_resume_validation_and_batched_greedy():
    import os,time,json
    import yaml
    from dataclasses import replace
    from aicup_solar.vlm import finetune,describe
    root=Path(os.environ.get('AICUP_DATA_ROOT','D:/aicup-solar' if os.name=='nt' else '/mnt/d/aicup-solar'))
    output=root/'runs'/f'wp4-text-{time.time_ns()}'
    config=yaml.safe_load(Path('configs/text_vlm.yaml').read_text())['vlm']
    config.pop('optimizer_steps',None)
    config.update(size='2B',weights_root=str(root/'weights'),epochs=2,max_steps=4,
        lora_dropout=.1,lora_target_modules=['q_proj','v_proj'],warmup_steps=1,lr_schedule='cosine',
        max_grad_norm=1.,save_every=2,validate_every=2,validation_examples=2,
        validation_generation=dict(max_new_tokens=8,do_sample=False),crop_jitter=dict(translation=.1,scale=.1))
    samples=generate_samples(8,seed=7)
    # Three examples per epoch exercises partial accumulation and epoch reshuffle.
    training=[replace(s,instances=s.instances[:1]) for s in samples[:3]]
    validation=samples[4:5]
    start=time.perf_counter()
    full=finetune(training,config,output/'full',validation=validation)
    finetune(training,config,output/'resumed',validation=validation,stop_after_steps=2)
    resumed=finetune(training,config,output/'resumed',validation=validation,resume=output/'resumed/last/checkpoint.pt')
    a=torch.load(output/'full/last/checkpoint.pt',map_location='cpu',weights_only=False)
    b=torch.load(output/'resumed/last/checkpoint.pt',map_location='cpu',weights_only=False)
    delta=max(float((a['parameters'][k]-b['parameters'][k]).abs().max()) for k in a['parameters'])
    for k in a['parameters']: torch.testing.assert_close(a['parameters'][k],b['parameters'][k],rtol=1e-5,atol=1e-6)
    assert (output/'full/best/adapter_model.safetensors').exists()
    config['generation']=dict(max_new_tokens=8,do_sample=False)
    single,_=describe(validation,config,output/'full/last')
    batch,report=describe(validation,config|{'inference_batch_size':2},output/'full/last')
    pointer=__import__('json').loads((output/'full/checkpoint_index.json').read_text())
    assert pointer['best']['step']>=2 and pointer['last']['step']==4
    with pytest.raises(ValueError,match='explicit'):describe(validation,config,output/'full')
    _,best_report=describe(validation,config,output/'full',checkpoint_choice='best')
    assert Path(best_report['checkpoint_path']).name=='best'
    assert any(c['instances']>1 and len(set(c['real_input_tokens']))>1 for c in report['calls'])
    assert [i.text for s in single for i in s.instances]==[i.text for s in batch for i in s.instances]
    result=dict(seconds=time.perf_counter()-start,max_parameter_difference=delta,training=full['loop'],inference=report)
    (output/'smoke.json').write_text(json.dumps(result,indent=2))
    print('WP4_TEXT',json.dumps(dict(seconds=result['seconds'],max_parameter_difference=delta,output=str(output))))
