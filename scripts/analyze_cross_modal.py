"""Training annotations only: relative-layout association, not identity proof."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aicup_solar.schema import samples_from_json
from aicup_solar.causes import cause
from aicup_solar.cross_modal import layout_matches


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp9'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if a.root.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.root.resolve().is_relative_to(Path('D:/aicup-solar/data').resolve()):p.error('Outputs must stay outside repo and original data')
    samples=samples_from_json((a.root.parent/'wp7/prepared/train.json').read_text(encoding='utf-8'))
    frames={}
    for s in samples:frames.setdefault(s.metadata['frame_id'],{})[s.metadata['modality']]=s
    rows=[]
    for threshold in [.03,.05,.1]:
        totals=dict(frames=0,qualified_frames=0,crack_gt=0,panel_gt=0,cooccurring_frames=0,
                    matched_panel=0,matched_crack=0,both=0,qualified_panel=0,qualified_crack=0,qualified_both=0,null_expected=0.)
        group_stats={}
        for pair in frames.values():
            eo,ir=pair['EO'],pair['IR'];es=eo.instances;rs=ir.instances
            cracks={i for i,x in enumerate(es) if x.label=='crack'}
            panels={i for i,x in enumerate(rs) if x.label=='hotspot' and x.text and cause(x.label,x.text)=='panel_break'}
            matches=layout_matches([x.polygon for x in es],[x.polygon for x in rs],threshold)
            qualified=min(len(es),len(rs))>=3 and min(len(es),len(rs))/max(len(es),len(rs))>=.8 and len(matches)/min(len(es),len(rs))>=.8
            totals['frames']+=1;totals['qualified_frames']+=int(qualified);totals['crack_gt']+=len(cracks);totals['panel_gt']+=len(panels)
            totals['cooccurring_frames']+=int(bool(cracks and panels))
            stats=group_stats.setdefault(eo.group_id,dict(frames=0,panel_gt=0,crack_gt=0,matched=0,both=0,qualified_panel=0,qualified_both=0))
            stats['frames']+=1;stats['panel_gt']+=len(panels);stats['crack_gt']+=len(cracks)
            for i,j,d in matches:
                totals['matched_panel']+=int(j in panels);totals['matched_crack']+=int(i in cracks)
                totals['both']+=int(i in cracks and j in panels)
                if j in panels:totals['null_expected']+=len(cracks)/len(es)
                if qualified:
                    totals['qualified_panel']+=int(j in panels);totals['qualified_both']+=int(i in cracks and j in panels)
                    totals['qualified_crack']+=int(i in cracks)
                    stats['qualified_panel']+=int(j in panels);stats['qualified_both']+=int(i in cracks and j in panels)
                if j in panels:
                    stats['matched']+=1;stats['both']+=int(i in cracks)
        totals['panel_to_crack']=totals['both']/totals['matched_panel'] if totals['matched_panel'] else None
        totals['qualified_panel_coverage']=totals['qualified_panel']/totals['panel_gt'] if totals['panel_gt'] else None
        totals['qualified_panel_to_crack']=totals['qualified_both']/totals['qualified_panel'] if totals['qualified_panel'] else None
        totals['crack_to_panel']=totals['both']/totals['matched_crack'] if totals['matched_crack'] else None
        totals['qualified_crack_to_panel']=totals['qualified_both']/totals['qualified_crack'] if totals['qualified_crack'] else None
        rows.append(dict(distance=threshold,**totals,groups=group_stats))
    baseline=rows[1]
    high=bool(baseline['qualified_panel_coverage'] is not None and baseline['qualified_panel_coverage']>=.8 and baseline['qualified_panel_to_crack']>=.8)
    result=dict(method='mutual-nearest normalized polygon-layout positions; no labels used in matching',rows=rows,
                high_confidence_association=high,
                exploratory_local_signal=baseline['matched_panel']/baseline['panel_gt']>=.8 and baseline['panel_to_crack']>=.8,
                note='Approximate correspondence; repeated frames and a single physical source are not independent identity evidence')
    (a.root/'cross-modal-report.json').write_text(json.dumps(result,indent=1),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
