"""Adversarial contracts for the framework paths we replace."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import yaml
from aicup_solar.synthetic import generate_samples
from aicup_solar.split import Fold
from aicup_solar.segmentation import export_dataset,input_image,train


def native_dataset(tmp_path,channels,shape=(129,257),augment=False):
    from aicup_solar.mask_dataset import NativeMaskDataset
    from ultralytics.cfg import get_cfg
    config=yaml.safe_load(Path('configs/seg_native.yaml').read_text())
    if channels==3:config['inputs']=config['inputs'][:1]
    config['native_fill']=[31,72,119,0][:channels]
    samples=generate_samples(4,size=shape,seed=7)
    path=export_dataset(samples,Fold((0,1),(2,3)),config,tmp_path/'data')
    hyp=get_cfg(overrides=dict(mosaic=0.,scale=.2,translate=.1,fliplr=.5,flipud=.5,hsv_h=0.,hsv_s=0.,hsv_v=0.))
    ds=NativeMaskDataset(img_path=str(path.parent/('images/train' if augment else 'images/val')),
        imgsz=128,data=yaml.safe_load(path.read_text()),task='segment',augment=augment,hyp=hyp,rect=False)
    return samples,config,ds


@pytest.mark.parametrize('channels',[3,4])
@pytest.mark.parametrize('shape',[(129,257),(256,131)])
def test_native_training_predictor_network_tensor_exact(tmp_path,channels,shape):
    from aicup_solar.native_preprocess import NativeSegmentationPredictor
    samples,config,ds=native_dataset(tmp_path,channels,shape)
    sample=samples[int(Path(ds.im_files[0]).stem)]
    image,_=input_image(sample,config)
    source=image[...,::-1].copy() if channels==3 else image
    predictor=NativeSegmentationPredictor(overrides=dict(imgsz=128,rect=False),native_fill=config['native_fill'])
    predictor.imgsz=[128,128];predictor.device=torch.device('cpu');predictor.model=SimpleNamespace(fp16=False)
    actual=predictor.preprocess([source])[0]
    torch.testing.assert_close(actual,ds[0]['img'].float()/255,rtol=0,atol=0)
    assert ds[0]['ori_shape']==shape and ds[0]['masks'].shape[1:]==(128,128)


def test_standard_polygon_framework_resize_difference_is_explicit(tmp_path):
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    samples,config,ds=native_dataset(tmp_path,4)
    official=YOLODataset(img_path=str(Path(ds.im_files[0]).parent),imgsz=128,data=ds.data,
        task='segment',augment=False,hyp=get_cfg(overrides=dict(overlap_mask=False,mask_ratio=1)),rect=False)
    sample=samples[int(Path(official.im_files[0]).stem)]
    image,_=input_image(sample,config)
    predictor=SegmentationPredictor(overrides=dict(imgsz=128,rect=False))
    predictor.imgsz=[128,128];predictor.device=torch.device('cpu')
    predictor.model=SimpleNamespace(fp16=False,dynamic=False,format='pt',stride=32)
    actual=predictor.preprocess([image])[0]
    # Official dataset downsamples before LetterBox; predictor resizes once.
    # Preserve that upstream choice for the optional built-in polygon path.
    assert not torch.equal(actual,official[0]['img'].float()/255)


@pytest.mark.parametrize('shape',[(129,257),(256,131)])
@pytest.mark.parametrize('native',[True,False])
def test_real_validator_perfect_predictions(tmp_path,shape,native):
    from ultralytics.models.yolo.segment.val import SegmentationValidator
    from ultralytics.utils import ops
    from ultralytics.utils.metrics import SegmentMetrics
    _,_,ds=native_dataset(tmp_path,4,shape)
    batch=ds.collate_fn([ds[0]])
    val=SegmentationValidator(args=dict(overlap_mask=False,mask_ratio=1,plots=False))
    val.device=torch.device('cpu');val.process=ops.process_mask_native if native else ops.process_mask
    prepared=val._prepare_batch(0,batch)
    pred={key:prepared[key].clone() for key in ('cls','bboxes','masks')}
    matches=val._process_batch(pred,prepared)
    assert matches['tp'].all() and matches['tp_m'].all()
    metrics=SegmentMetrics(names={i:str(i) for i in range(3)})
    cls=prepared['cls'].numpy()
    metrics.update_stats(dict(**matches,conf=np.ones(len(cls)),pred_cls=cls,target_cls=cls,
                              target_img=np.unique(cls),im_name='perfect-synthetic'))
    metrics.process()
    assert metrics.box.map>.99 and metrics.seg.map>.99


@pytest.mark.parametrize('option',['rect','multi_scale','cache','bgr','resume'])
def test_unsupported_training_options_fail_before_export(tmp_path,option):
    config=yaml.safe_load(Path('configs/seg_native.yaml').read_text())
    config.update(output=str(tmp_path/'out'),ledger=str(tmp_path/'ledger.jsonl'))
    config['training'][option]=True if option not in ('multi_scale','bgr') else .5
    with pytest.raises(ValueError,match='not support'):train(generate_samples(4),Fold((0,1),(2,3)),config,Path.cwd())
    assert not (tmp_path/'out/dataset').exists()


class WorkerProbe(torch.utils.data.Dataset):
    def __init__(self,dataset):self.dataset=dataset
    def __len__(self):return 8
    def __getitem__(self,index):
        import hashlib
        info=torch.utils.data.get_worker_info()
        item=self.dataset[index%len(self.dataset)]
        return info.id,int(torch.initial_seed()),np.random.random(),hashlib.sha256(item['img'].numpy().tobytes()).hexdigest()


@pytest.mark.slow
def test_windows_spawn_workers_distinct_and_repeatable(tmp_path):
    from ultralytics.data.build import seed_worker
    _,_,ds=native_dataset(tmp_path,4,augment=True)
    def run():
        loader=torch.utils.data.DataLoader(WorkerProbe(ds),batch_size=None,num_workers=2,
          multiprocessing_context='spawn',worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(17))
        return list(loader)
    a,b=run(),run()
    assert a==b
    assert {r[0] for r in a}=={0,1} and len({r[1] for r in a})==2
    assert [r[2:] for r in a if r[0]==0]!=[r[2:] for r in a if r[0]==1]


@pytest.mark.slow
def test_real_vlm_prompt_pixels_and_adapter_reload_logits():
    import gc,json,os,time
    from peft import prepare_model_for_kbit_training,get_peft_model,LoraConfig,PeftModel
    from aicup_solar.vlm import load_official,messages
    from aicup_solar.sparse_loss import qwen_sparse_loss
    root=Path(os.environ.get('AICUP_DATA_ROOT','D:/aicup-solar' if os.name=='nt' else '/mnt/d/aicup-solar'))
    config=yaml.safe_load(Path('configs/text_train.yaml').read_text())['vlm']
    config.update(size='2B',side=64,weights_root=str(root/'weights'))
    sample=generate_samples(1,seed=8)[0];instance=sample.instances[0]
    full=messages(sample,instance,config,answer=True)
    prompt=messages(sample,instance,config)
    for a,b in zip(full[0]['content'][:2],prompt[0]['content'][:2]):
        np.testing.assert_array_equal(np.array(a['image']),np.array(b['image']))
    assert full[0]['content'][2]==prompt[0]['content'][2]
    model,processor,_=load_official(config)
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    targets=[n for n,_ in model.named_modules() if '.language_model.' in n and n.endswith(('.q_proj','.v_proj'))]
    model=get_peft_model(model,LoraConfig(r=2,lora_alpha=4,target_modules=targets,lora_dropout=0,task_type='CAUSAL_LM'))
    cpu=processor.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
    batch=processor.apply_chat_template(full,tokenize=True,add_generation_prompt=False,return_dict=True,return_tensors='pt').to('cuda')
    prefix=cpu['input_ids'].shape[1]
    torch.testing.assert_close(cpu['input_ids'][0],batch['input_ids'][0,:prefix].cpu(),rtol=0,atol=0)
    for key in ('pixel_values','image_grid_thw'):torch.testing.assert_close(cpu[key],batch[key].cpu(),rtol=0,atol=0)
    labels=batch['input_ids'].clone();labels[:,:prefix]=-100
    model.train();loss=qwen_sparse_loss(model,batch,labels);loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:p.add_(p.grad,alpha=-.001)
    model.eval()
    with torch.no_grad():expected=model(**batch,logits_to_keep=1).logits.float().cpu()
    output=root/'runs'/f'wp6-reload-{time.time_ns()}';model.save_pretrained(output)
    del model;gc.collect();torch.cuda.empty_cache()
    model,_,_=load_official(config)
    model=PeftModel.from_pretrained(model,output);model.eval()
    with torch.no_grad():unprepared=model(**batch,logits_to_keep=1).logits.float().cpu()
    before_delta=float((expected-unprepared).abs().max())
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    with torch.no_grad():actual=model(**batch,logits_to_keep=1).logits.float().cpu()
    delta=float((expected-actual).abs().max())
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-4)
    (output/'audit.json').write_text(json.dumps(dict(max_logit_difference=delta,unprepared_max_difference=before_delta,prompt_and_pixels_equal=True)))


@pytest.mark.slow
def test_native_actual_amp_ema_workers_and_close_mosaic():
    import os,time,json
    from aicup_solar.split import grouped_folds
    root=Path(os.environ.get('AICUP_DATA_ROOT','D:/aicup-solar' if os.name=='nt' else '/mnt/d/aicup-solar'))
    config=yaml.safe_load(Path('configs/seg_native.yaml').read_text())
    config.update(output=str(root/'runs'/f'wp6-amp-{time.time_ns()}'),model=str(root/'yolo11n-seg.pt'),ledger=str(root/'runs/wp6-ledger.jsonl'))
    config['training'].update(epochs=2,workers=2,mosaic=1.,close_mosaic=1,amp=True)
    samples=generate_samples(12,size=(129,257),seed=7)
    result=train(samples,grouped_folds(samples,3,seed=7)[0],config,Path.cwd())
    assert result['amp_enabled'] and result['ema_updates']>0 and result['native_mosaic_end']==0
    Path(config['output'],'audit.json').write_text(json.dumps(result))
