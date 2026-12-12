"""Publish numeric-only WP10 tables and explicit full-budget eligibility."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from summarize_anomaly_validation import aggregate


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp10'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    repo=Path(__file__).resolve().parents[1];base={r['modality']:r for r in json.loads((repo/'collaboration/evidence/wp9-validation-base.json').read_text())}
    lines=['# WP10 B：數值表','', '每格為 AP / AUC / Recall@precision>=.9。匿名70/30是代理，不是時間切分。小預算3×100，完整12×300；不是官方TIoU。','',
           '|模態|版本／比例|來源macro|匿名代理|','|---|---|---|---|'];numeric=[];full=[]
    def fmt(m):return '/'.join(f'{m[k]:.6f}' for k in ['ap','auc','recall_at_precision90'])
    for modality in ['EO','IR']:
        for recipe in ['r0','r25','r50','r75','only']:
            revision='v1' if recipe=='r0' else 'v2';tag=f'wp10-screen-{recipe}-{revision}'
            row=aggregate(a.root,modality,tag);numeric.append(row)
            lines.append(f'|{modality}|{revision}/{recipe}|{fmt(row["source_macro"])}|{fmt(row["anonymous70"])}|')
    lines+=['','## 各來源，小預算','', '|模態|比例|留出來源|AP|AUC|R90|','|---|---|---|---:|---:|---:|']
    for row in numeric:
        for case in row['source_cases']:
            m=case['metrics'];lines.append(f'|{row["modality"]}|{row["tag"]}|{case["case"]}|{m["ap"]:.6f}|{m["auc"]:.6f}|{m["recall_at_precision90"]:.6f}|')
    for modality in ['EO','IR']:
        for recipe in ['r25','r50','r75','only']:
            tag=f'wp10-full-{recipe}-v2'
            if not (a.root/f'{modality}-{tag}-anonymous70-report.json').exists():continue
            row=aggregate(a.root,modality,tag);b=base[modality]
            row['ap_gain']=row['source_macro']['ap']-b['source_macro']['ap'];row['proxy_ap_drop']=b['anonymous70']['ap']-row['anonymous70']['ap']
            row['eligible']=row['ap_gain']>=.1-1e-12 and row['proxy_ap_drop']<=.01+1e-12;full.append(row)
    lines+=['','## 完整預算','', '|模態／比例|來源macro|匿名代理|來源AP增量|代理AP下降|達工單判準|','|---|---|---|---:|---:|---|']
    for row in full:
        lines.append(f'|{row["modality"]}/{row["tag"]}|{fmt(row["source_macro"])}|{fmt(row["anonymous70"])}|{row["ap_gain"]:.6f}|{row["proxy_ap_drop"]:.6f}|{row["eligible"]}|')
    lines+=['','|模態／比例|留出來源|AP|AUC|R90|','|---|---|---:|---:|---:|']
    for row in full:
        for case in row['source_cases']:
            m=case['metrics'];lines.append(f'|{row["modality"]}/{row["tag"]}|{case["case"]}|{m["ap"]:.6f}|{m["auc"]:.6f}|{m["recall_at_precision90"]:.6f}|')
    selection={m:sorted([r for r in full if r['modality']==m and r['eligible']],key=lambda r:r['source_macro']['ap'],reverse=True) for m in ['EO','IR']}
    (a.root/'selection.json').write_text(json.dumps(selection,indent=1),encoding='utf-8')
    (repo/'collaboration/evidence/wp10-confirm.json').write_text(json.dumps(full,indent=1),encoding='utf-8')
    (repo/'collaboration/reports/WP10_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(eligible={m:[r['tag'] for r in rows] for m,rows in selection.items()},completed_full=len(full))))


if __name__=='__main__':main()
