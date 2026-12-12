"""One-line mutants in disposable source copies; NEVER edits production sources."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path

MUTANTS=[
 ('repair_polygon','geometry.py','shapely.make_valid(value)','value','test_geometry.py'),
 ('clip_polygon','geometry.py','box(0, 0, width, height)','box(0, 0, height, width)','test_geometry.py'),
 ('polygon_iou','geometry.py','a.intersection(b).area / union','a.union(b).area / union','test_geometry.py'),
 ('polygons_to_mask','geometry.py','x = np.arange(w) + 0.5','x = np.arange(w) + 1.5','test_geometry.py'),
 ('placeholder_greedy_iou','scoring.py','if iou >= threshold:','if iou > threshold:','test_split_scoring.py'),
 ('placeholder_detection_f1','scoring.py','2*len(matches)/denominator','len(matches)/denominator','test_split_scoring.py'),
 ('weighted_total','scoring.py','/(localization_weight+text_weight)','/1','test_split_scoring.py'),
 ('grouped_folds','split.py','("group", sample.group_id)','("group", sample.sample_id)','test_split_scoring.py'),
 ('undo_flip','seg_ensemble.py','p = p[:, ::-1]','p = p[::-1, :]','test_roi_probabilities.py'),
 ('add_rois','seg_ensemble.py','bx-x0:bx-x0+second.probability.shape[1]]+=','bx-x0:bx-x0+second.probability.shape[1]]=','test_roi_probabilities.py'),
 ('labeled_causal_loss','sparse_loss.py','hidden[:, :-1][active]','hidden[:, 1:][active]','test_text_pipeline.py'),
 ('validate_predictions','submission.py','len(instance.text)>maximum','len(instance.text)>=maximum','test_submission.py'),
]


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
 repo=Path(__file__).resolve().parents[1];a.root.mkdir(parents=True,exist_ok=False)
 report=[]
 for name,file,old,new,test in MUTANTS:
  target=a.root/name/'aicup_solar';shutil.copytree(repo/'src/aicup_solar',target,ignore=shutil.ignore_patterns('__pycache__'))
  path=target/file;text=path.read_text(encoding='utf-8')
  if text.count(old)!=1:raise ValueError(f'{name}: expected one replacement, got {text.count(old)}')
  path.write_text(text.replace(old,new,1),encoding='utf-8')
  env=os.environ|{'PYTHONPATH':str(target.parent)}
  start=time.perf_counter()
  with (a.root/f'{name}.log').open('w',encoding='utf-8') as log:
   result=subprocess.run([sys.executable,'-m','pytest','-q',str(repo/'tests'/test),'-o',f'pythonpath={target.parent}'],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
  text=(a.root/f'{name}.log').read_text(encoding='utf-8')
  killed=result.returncode==1 and ' failed' in text
  row=dict(function=name,file=file,old=old,new=new,exit_code=result.returncode,killed=killed,seconds=time.perf_counter()-start)
  report.append(row);print(json.dumps(row),flush=True)
 (a.root/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 if any(not r['killed'] for r in report):raise SystemExit(1)

if __name__=='__main__':main()
