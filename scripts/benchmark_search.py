"""Re-evaluate an immutable rehearsal cache with optimized search, no retraining."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
 from aicup_solar.schema import samples_from_json
 from aicup_solar.split import grouped_folds
 from aicup_solar.seg_ensemble import load_cache
 from aicup_solar.cross_validation import search_holdout
 from aicup_solar.scoring import evaluate,placeholder_greedy_iou,placeholder_detection_f1,placeholder_exact_text,placeholder_macro_mean,weighted_total
 start=time.perf_counter()
 tuning=samples_from_json((root/'tuning.json').read_text());held=samples_from_json((root/'heldout.json').read_text())
 probs=[None]*len(tuning)
 for i,fold in enumerate(grouped_folds(tuning,2,seed=43)):
  for j,p in zip(fold.val_indices,load_cache(root/f'oof/fold-{i}/probabilities.npz',[tuning[j] for j in fold.val_indices])):probs[j]=p
 hp=load_cache(root/'heldout.npz',held)
 load_seconds=time.perf_counter()-start;start=time.perf_counter()
 def score(gt,pred):return evaluate(gt,pred,matcher=placeholder_greedy_iou,localization=placeholder_detection_f1,text=placeholder_exact_text,
   combine=weighted_total(1,0),aggregate=placeholder_macro_mean,scoring_name='placeholder_rehearsal',is_placeholder=True)['overall']['total']
 result=search_holdout(tuning,probs,held,hp,dict(conf=[.001,.05],mask_threshold=[.4,.5],min_area=[1,32],simplify_tolerance=[0,2]),score)
 baseline=json.loads((root/'search.json').read_text())
 assert result==baseline,'Optimized search changed score rows, selected parameters or report result'
 report=dict(load_seconds=load_seconds,search_seconds=time.perf_counter()-start,exactly_equal=True,grid_rows=len(result['grid']))
 (root/'search-optimized-benchmark.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
