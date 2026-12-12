"""Verify the literal existing WP7 classifier control after serial stage1 ends.

No fitting or threshold selection: original checkpoints, threshold .5, no cap.
Adding this required fixed control can only make the stage1 gate harder.
"""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,torch,yaml
import wp14_relative_cnn as w
from aicup_solar import module_cls as mc
from aicup_solar.gpu_guard import require_idle


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'));p.add_argument('--out',type=Path,default=Path('D:/aicup-solar/runs/wp14'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    summary_path=a.out/'stage1-summary.json';s=json.loads(summary_path.read_text())
    if s.get('current_control_complete'):raise FileExistsError('Frozen current control already verified; reuse summary')
    budget_path=a.out/'gpu-budget.json';budget=json.loads(budget_path.read_text())
    if budget.get('active'):raise RuntimeError('Existing GPU model still active; do not run another job')
    if budget['seconds']+600>8*3600:raise RuntimeError('Insufficient budget for fixed-control inference')
    truth,oof=w.load(a);slices,groups,_=w.slices(oof)
    scorer=w.ri.SoftHotspot({x.sample_id:x for x in truth},{x.sample_id:[i.polygon for i in x.instances] for x in oof},slices)
    folds=yaml.safe_load((w.REPO/'configs/official_split.yaml').read_text())['folds']
    z={m:np.load(a.out/'banks'/('oof-'+m)/'z.npy') for m in w.MODES}
    combined={name:{m:np.zeros(len(groups),bool) for m in w.MODES} for name in ['current_wp7','current_wp7_blob8']}
    sources=[];start=time.perf_counter();budget['active']=dict(name='literal-current-wp7-control',started=time.time());w.dump(budget_path,budget)
    try:
        for k,held in enumerate(folds):
            check=require_idle();torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats()
            path=a.root/'cls'/f'IR-fold{k}.pt';digest=w.sha(path)
            model=mc.ModuleNet(pretrained=False).cuda().eval();state=torch.load(path,map_location='cpu',weights_only=True)
            model.load_state_dict(state['model'] if 'model' in state else state)
            pred=w.predict(model,a,'baseline',groups,held,start+8*3600-budget['seconds'])
            dest=a.out/'models'/f'wp14-current-wp7-fold{k}-probabilities.npz'
            if dest.exists():raise FileExistsError(dest)
            np.savez(dest,**pred);sources.append(dict(fold=k,checkpoint_sha256=digest,probability_sha256=w.sha(dest),peak_vram_bytes=torch.cuda.max_memory_allocated()))
            mask=np.isin(groups,held);ids={x.sample_id for x in truth if x.group_id in held}
            for name in combined:
                s['folds'][k]['metrics'][name]={}
                s['folds'][k]['thresholds'][name]=dict(value=.5,fixed_current_pipeline=True)
                for m in w.MODES:
                    if not np.isfinite(pred[m][mask]).all():raise ValueError('Missing current classifier predictions')
                    hit=(pred[m]>=.5)|((z[m]>=8) if name.endswith('_blob8') else False)
                    combined[name][m][mask]=hit[mask];s['folds'][k]['metrics'][name][m]=scorer.score(hit,ids)
            del model,state;torch.cuda.empty_cache()
    finally:
        seconds=time.perf_counter()-start;budget['seconds']+=seconds;budget['runs'].append(dict(name='literal-current-wp7-control',seconds=seconds));budget.pop('active',None);w.dump(budget_path,budget)
    for name,values in combined.items():
        s['results'][name]={m:scorer.score(hit) for m,hit in values.items()}
        s['recolour_mean'][name]=float(np.mean([s['results'][name][m]['f1'] for m in w.MODES[1:]]))
    controls=['blob8','baseline','baseline_blob8','current_wp7','current_wp7_blob8']
    s['original_stage1_gate_before_literal_control']=s['stage1_pass']
    s['strongest_control']=max(controls,key=lambda name:s['recolour_mean'][name]);s['stage1_pass']=s['recolour_mean'][s['best_main']]>s['recolour_mean'][s['strongest_control']]
    s['current_control_complete']=True;s['current_control_sources']=sources;s['current_control_code_sha256']=w.sha(__file__);s['current_control_seconds']=seconds;s['gpu_budget']=budget
    w.dump(summary_path,s)
    print(json.dumps(dict(stage='literal_current_control',recolour_mean={name:s['recolour_mean'][name] for name in combined},strongest=s['strongest_control'],stage1_pass=s['stage1_pass'],gpu_hours=budget['seconds']/3600)),flush=True)


if __name__=='__main__':main()
