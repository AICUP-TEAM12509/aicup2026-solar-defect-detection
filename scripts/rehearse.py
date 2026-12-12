"""Synthetic scale rehearsal, isolated measured stages; NO competition adapter."""
import argparse,json,os,subprocess,sys,time,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def write(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')
def stage(name,root,args):
 import yaml
 from dataclasses import replace
 from aicup_solar.schema import samples_to_json,samples_from_json
 from aicup_solar.split import grouped_folds,Fold
 repo=Path(__file__).resolve().parents[1]
 def save(name,samples): (root/name).write_text(samples_to_json(samples),encoding='utf-8')
 def load(name): return samples_from_json((root/name).read_text(encoding='utf-8'))
 def cli(script,*options):subprocess.run([sys.executable,str(repo/'scripts'/script),*map(str,options)],check=True)
 if name=='generate':
  from aicup_solar.synthetic import generate_lazy_dataset
  samples=generate_lazy_dataset(root/'data',count=args.count,size=tuple(args.size),ir_size=tuple(args.ir_size),instances_per_image=args.instances,seed=42)
  save('samples.json',samples)
 elif name=='split':
  samples=load('samples.json');outer=grouped_folds(samples,3,seed=42)[0]
  save('tuning.json',[samples[i] for i in outer.train_indices]);save('heldout.json',[samples[i] for i in outer.val_indices])
  config=yaml.safe_load((repo/'configs/seg_native.yaml').read_text())
  config.update(output=str(root/'oof'),model=str(Path(args.data_root)/'yolo11n-seg.pt'),ledger=str(root/'ledger.jsonl'),
    split=dict(n_splits=2,seed=43,fold=0),tta=['identity','h'],class_names=sorted({i.label for s in samples for i in s.instances}))
  config['training'].update(imgsz=320,batch=4,epochs=1,workers=2,close_mosaic=0,mosaic=.5,scale=.15,translate=.1)
  config['prediction'].update(imgsz=320,max_det=12,conf=.001,mask_threshold=.5)
  (root/'seg.yaml').write_text(yaml.safe_dump(config))
 elif name=='train':
  from aicup_solar.segmentation import train
  samples=load('tuning.json');config=yaml.safe_load((root/'seg.yaml').read_text())
  folds=grouped_folds(samples,2,seed=43);results=[]
  for i,fold in enumerate(folds):
   result=Path(root/f'training-{i}.json')
   if not result.exists():write(result,train(samples,fold,config|dict(output=str(root/f'training-{i}')),repo))
   results.append(json.loads(result.read_text()))
  samples=load('samples.json');outer=grouped_folds(samples,3,seed=42)[0]
  outer_result=root/'training-outer.json'
  if not outer_result.exists():write(outer_result,train(samples,outer,config|dict(output=str(root/'training-outer')),repo))
 elif name=='oof':
  from aicup_solar.cross_validation import run_oof
  from aicup_solar.seg_ensemble import predict_probabilities,save_cache,instantiate
  from aicup_solar.provenance import attach
  samples=load('tuning.json');held=load('heldout.json');config=yaml.safe_load((root/'seg.yaml').read_text())
  folds=grouped_folds(samples,2,seed=43)
  def trained(samples,fold,config,repo):return json.loads((root/f'training-{folds.index(fold)}.json').read_text())
  run_oof(samples,config,repo,train_fn=trained)
  weights=json.loads((root/'training-outer.json').read_text())['weights']
  probs,source=predict_probabilities(held,config,weights,repo,return_source=True)
  save_cache(root/'heldout.npz',held,probs)
  save('heldout-predictions.json',attach(instantiate(held,probs,conf=.001,min_area=1),'segmentation',source))
 elif name=='search':
  from aicup_solar.cross_validation import search_holdout
  from aicup_solar.seg_ensemble import load_cache,instantiate
  from aicup_solar.provenance import attach,artifacts,config_sha
  from aicup_solar.scoring import evaluate,placeholder_greedy_iou,placeholder_detection_f1,placeholder_exact_text,placeholder_macro_mean,weighted_total
  tuning=load('tuning.json');held=load('heldout.json')
  config=yaml.safe_load((root/'seg.yaml').read_text())
  probs=[None]*len(tuning)
  for i,fold in enumerate(grouped_folds(tuning,2,seed=43)):
   for j,p in zip(fold.val_indices,load_cache(root/f'oof/fold-{i}/probabilities.npz',[tuning[j] for j in fold.val_indices])):probs[j]=p
  def score(gt,pred):return evaluate(gt,pred,matcher=placeholder_greedy_iou,localization=placeholder_detection_f1,text=placeholder_exact_text,
    combine=weighted_total(1,0),aggregate=placeholder_macro_mean,scoring_name='placeholder_rehearsal',is_placeholder=True)['overall']['total']
  result=search_holdout(tuning,probs,held,load_cache(root/'heldout.npz',held),dict(conf=[.001,.05],mask_threshold=[.4,.5],min_area=[1,32],simplify_tolerance=[0,2]),score)
  write(root/'search.json',result)
  selected=instantiate(load('heldout-predictions.json'),load_cache(root/'heldout.npz',held),**result['selected'])
  save('heldout-predictions.json',attach(selected,'postprocessing',dict(artifacts=artifacts([root/'search.json']),
      config_sha256=config_sha(result['selected']),parameters=result['selected'],is_placeholder=True)))
 elif name=='baseline':
  config=yaml.safe_load((repo/'configs/text_baseline.yaml').read_text());config.update(output=str(root/'baseline'),ledger=str(root/'ledger.jsonl'))
  (root/'baseline.yaml').write_text(yaml.safe_dump(config))
  cli('train_text.py','--data',root/'tuning.json','--config',root/'baseline.yaml')
  cli('predict_text.py','--data',root/'heldout-predictions.json','--config',root/'baseline.yaml','--checkpoint',root/'baseline','--output',root/'text-predictions.json')
 elif name=='vlm':
  training=load('tuning.json')[:4];validation=load('heldout.json')[:2]
  # Ground-truth crops only for this explicit VLM wiring subset; export uses predictions.
  save('vlm-train.json',[replace(s,instances=s.instances[:1]) for s in training]);save('vlm-val.json',[replace(s,instances=s.instances[:1]) for s in validation])
  config=yaml.safe_load((repo/'configs/text_train.yaml').read_text());config.update(output=str(root/'vlm'),ledger=str(root/'ledger.jsonl'))
  config['vlm'].update(size='2B',side=64,weights_root=str(Path(args.data_root)/'weights'),epochs=1,max_steps=2,validate_every=2,save_every=2,
    generation=dict(max_new_tokens=8,do_sample=False),validation_generation=dict(max_new_tokens=8,do_sample=False))
  (root/'vlm.yaml').write_text(yaml.safe_dump(config))
  cli('train_text.py','--data',root/'vlm-train.json','--validation',root/'vlm-val.json','--config',root/'vlm.yaml')
  cli('predict_text.py','--data',root/'vlm-val.json','--config',root/'vlm.yaml','--checkpoint',root/'vlm','--checkpoint-choice','best','--output',root/'vlm-predictions.json')
  cli('score_pipeline.py','--truth',root/'vlm-val.json','--predictions',root/'vlm-predictions.json','--config',repo/'configs/scoring_placeholder.yaml','--output',root/'vlm-score.json')
 elif name=='export':
  config=yaml.safe_load((repo/'configs/export_demo.yaml').read_text());config['ledger']=str(root/'ledger.jsonl')
  (root/'export.yaml').write_text(yaml.safe_dump(config))
  cli('export_submission.py','--expected',root/'heldout.json','--predictions',root/'text-predictions.json','--config',root/'export.yaml','--output',root/'export/demo.json')
  # Also exercise standalone standard segmentation and ensemble CLI with lazy sources.
  config=yaml.safe_load((root/'seg.yaml').read_text());save('tiny.json',load('heldout.json')[:2])
  models=[json.loads((root/f'training-{i}.json').read_text())['weights'] for i in range(2)]
  config['ensemble_models']=models;(root/'ensemble.yaml').write_text(yaml.safe_dump(config))
  cli('ensemble_seg.py','--data',root/'tiny.json','--config',root/'ensemble.yaml','--output',root/'ensemble-tiny.json')
  config.pop('ensemble_models');config.pop('tta');config['prediction'].pop('mask_threshold');(root/'single.yaml').write_text(yaml.safe_dump(config))
  cli('predict_seg.py','--data',root/'tiny.json','--config',root/'single.yaml','--weights',models[0],'--output',root/'single-tiny.json')
 else:raise ValueError(name)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--data-root',default='D:/aicup-solar')
 p.add_argument('--count',type=int,default=300);p.add_argument('--size',type=int,nargs=2,default=[768,1024]);p.add_argument('--ir-size',type=int,nargs=2,default=[384,512]);p.add_argument('--instances',type=int,default=10)
 p.add_argument('--stage');a=p.parse_args();a.root=a.root.resolve()
 if a.stage:
  import torch
  # Only our process allocator; CLI sub-process GPU peaks are sampled by parent.
  if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
  stage(a.stage,a.root,a)
  write(a.root/f'{a.stage}-allocator.json',dict(allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20))
  return
 import psutil
 a.root.mkdir(parents=True,exist_ok=False);rows=[]
 write(a.root/'parameters.json',vars(a)|dict(root=str(a.root)))
 for name in ['generate','split','train','oof','search','baseline','vlm','export']:
  start=time.perf_counter();peak_rss=0;peak_gpu=0
  command=[sys.executable,str(Path(__file__).resolve()),'--root',str(a.root),'--data-root',a.data_root,'--count',str(a.count),'--size',*map(str,a.size),'--ir-size',*map(str,a.ir_size),'--instances',str(a.instances),'--stage',name]
  with (a.root/f'{name}.log').open('w',encoding='utf-8') as log:
   process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
   while process.poll() is None:
    try:
     parent=psutil.Process(process.pid);children=[parent]+parent.children(recursive=True)
     peak_rss=max(peak_rss,sum(c.memory_info().rss for c in children if c.is_running()))
    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    try:
     gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
     peak_gpu=max(peak_gpu,max(map(int,gpu.strip().splitlines())))
    except (ValueError,subprocess.SubprocessError):pass
    time.sleep(.5)
  disk=sum(p.stat().st_size for p in a.root.rglob('*') if p.is_file())
  row=dict(stage=name,seconds=time.perf_counter()-start,peak_process_tree_rss_mib=peak_rss/2**20,
       sampled_device_used_mib=peak_gpu,cumulative_disk_bytes=disk,exit_code=process.returncode)
  rows.append(row);write(a.root/'resources.json',rows);print(json.dumps(row),flush=True)
  if process.returncode:raise SystemExit(f'{name} failed; inspect {a.root/name}.log')

if __name__=='__main__':main()
