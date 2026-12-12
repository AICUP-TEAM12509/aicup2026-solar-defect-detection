"""Three independent run means; macro std is across seed macros, ddof=1."""
import json,sys,hashlib
from pathlib import Path
import numpy as np


def main():
    if not sys.flags.isolated:raise SystemExit('Use python -I')
    root=Path('D:/aicup-solar/runs/wp11');result={};lines=['# WP11 A：三 seed 完整預算雜訊底線','',
        'seed為42/142/242，實際每來源沿用seed+來源序號；標準差為sample SD（ddof=1）。macro先在各seed內等權平均來源，再跨seed計算SD。','',
        '|模態|來源|AP mean±SD|R90 mean±SD|','|---|---|---|---|']
    for modality,groups in [('EO',['G01','G04','G07']),('IR',['G01','G02','G03','G04'])]:
        reports=[json.loads((root/f'{modality}-wp11-baseline-s{seed}-v1-source-report.json').read_text()) for seed in [42,142,242]]
        if any({r['case'] for r in report}!=set(groups) for report in reports):raise ValueError('Incomplete three-seed source grid')
        result[modality]=dict(seeds=[42,142,242],sources={},artifacts=[dict(path=r['checkpoint'],sha256=r['sha256']) for report in reports for r in report])
        for report in reports:
            for row in report:
                with Path(row['checkpoint']).open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=row['sha256']:raise ValueError('Baseline weight changed')
                path=Path(row['checkpoint']).with_suffix('.predictions.npz')
                result[modality]['artifacts'].append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        means=[]
        for group in groups+['macro']:
            values=np.array([[next(r['metrics'][key] for r in report if r['case']==group) if group!='macro' else np.mean([r['metrics'][key] for r in report]) for key in ['ap','recall_at_precision90','auc']] for report in reports])
            row=dict(mean=values.mean(0).tolist(),std=values.std(0,ddof=1).tolist(),seed_values=values.tolist(),columns=['ap','recall_at_precision90','auc'])
            result[modality]['sources'][group]=row
            lines.append(f'|{modality}|{group}|{row["mean"][0]:.6f}±{row["std"][0]:.6f}|{row["mean"][1]:.6f}±{row["std"][1]:.6f}|')
    lines.extend(['','完整預算12 epochs×300 iter、batch64，EO192×320／IR96×160、margin.25，原ResNet34與增強。詳細契約見WP11_PROTOCOL.md。',
        'cuDNN benchmark沿用既有True，故SD是三個seed/run的變異，亦包含可能的GPU非決定性；不是純seed效應消融，也不是新場景泛化的信賴區間。',
        '各seed全部來源等權平均；不依結果重挑seed。權重與逐實例機率在D:/aicup-solar/runs/wp11，標籤與影像不進git。',
        '', '```powershell','conda run -n aicup-solar python -I scripts/wp11_baseline.py','conda run -n aicup-solar python -I scripts/wp11_report_baseline.py','```'])
    Path('collaboration/evidence/wp11-baseline.json').write_text(json.dumps(result,indent=1),encoding='utf-8')
    (root/'baseline-identity.json').write_text(json.dumps(result,indent=1),encoding='utf-8')
    Path('collaboration/reports/WP11_NOISE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
